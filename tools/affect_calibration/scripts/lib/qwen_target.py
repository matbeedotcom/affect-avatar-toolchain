"""Qwen TargetLLM provider — CUDA / PyTorch sibling to MLXTargetLLM.

Used by 04_validate_pipeline.py when validating SAE-derived directions
against Qwen3.5-9B (or sibling Qwen models) on CUDA. Mirrors the
MLXTargetLLM public interface (`n_embd`, `model_id`, `num_hidden_layers`,
`generate_text`) but uses transformers + a forward hook on
`model.model.layers[layer]` for the steering injection site.

Lazy-imports torch and transformers so dry-run paths don't pay the load.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np


class QwenTargetLLM:
    """Concrete `TargetLLM` provider over a HuggingFace-loaded Qwen model.

    Steering protocol matches the MLX path: hook the residual stream output
    of `model.model.layers[layer]` and add `alpha * direction` post-block.
    Greedy decoding (`do_sample=False`) keeps the §4.6 validation gap a
    function of the direction, not sampling noise.
    """

    def __init__(
        self,
        model_id_or_path: str,
        *,
        device: str = "cuda",
        dtype: str = "bfloat16",
        max_response_tokens: int = 128,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self.model_id = model_id_or_path
        self.device = device
        self.max_response_tokens = int(max_response_tokens)

        torch_dtype = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }[dtype]

        self.tokenizer = AutoTokenizer.from_pretrained(model_id_or_path)
        self.model = (
            AutoModelForCausalLM.from_pretrained(model_id_or_path, torch_dtype=torch_dtype)
            .to(device)
            .eval()
        )

        self.n_embd: int = int(self.model.config.hidden_size)
        self.num_hidden_layers: int = int(self.model.config.num_hidden_layers)

    # ------------------------------------------------------------------
    # Generation (used by 04_validate_pipeline.py)
    # ------------------------------------------------------------------

    def generate_text(
        self,
        system_prompt: str,
        question: str,
        *,
        max_new_tokens: int = 128,
        layer: Optional[int] = None,
        direction: Optional[Sequence[float]] = None,
        alpha: float = 0.0,
    ) -> str:
        """Generate a text-only response, optionally steered.

        When `alpha != 0`, both `layer` and `direction` are required and a
        forward hook on `model.model.layers[layer]` adds `alpha * direction`
        to the post-block residual at every autoregressive step.
        """
        torch = self._torch

        if alpha != 0.0:
            if direction is None or layer is None:
                raise ValueError(
                    "steered generate_text() requires both `direction` and `layer`"
                )
            if not (0 <= layer < self.num_hidden_layers):
                raise ValueError(
                    f"layer {layer} out of range [0, {self.num_hidden_layers})"
                )
            v_arr = np.asarray(direction, dtype=np.float32).reshape(-1)
            if v_arr.size != self.n_embd:
                raise ValueError(
                    f"direction has {v_arr.size} dims; expected {self.n_embd}"
                )
            v = torch.from_numpy(v_arr).to(device=self.device, dtype=self.model.dtype)
            scaled = (alpha * v).contiguous()

            def hook(_module, _inputs, output):
                hidden = output[0] if isinstance(output, tuple) else output
                hidden = hidden + scaled
                if isinstance(output, tuple):
                    return (hidden,) + output[1:]
                return hidden

            handle = self.model.model.layers[layer].register_forward_hook(hook)
        else:
            handle = None

        try:
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": question})

            try:
                prompt = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,  # Qwen3 thinking-mode CoT preamble dominates short outputs
                )
            except TypeError:
                prompt = self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            except Exception:
                # Base models don't carry a chat template — fall back to plain
                # concatenation. Won't follow instructions as crisply but the
                # validation gap signal still works (Qwen base models have
                # baseline competence on simple completion tasks).
                prompt = (
                    f"{system_prompt}\n\n{question}\n" if system_prompt else f"{question}\n"
                )
            input_ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.device)

            n_input = input_ids.shape[1]

            with torch.no_grad():
                output_ids = self.model.generate(
                    input_ids,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    temperature=1.0,  # ignored under do_sample=False; silences a warning
                    pad_token_id=self.tokenizer.eos_token_id,
                )

            new_tokens = output_ids[0, n_input:]
            return self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        finally:
            if handle is not None:
                handle.remove()
