#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "torch>=2.4",
#     "transformers>=4.46",
#     "numpy>=1.26",
# ]
# ///
"""Generate steered + unsteered responses for human/Claude judgment.

Producer half of the SAE-direction validation. Replaces 04_validate_pipeline.py's
inline judge call with a file-based handoff: this script generates all responses,
dumps them to JSON, and a human (or Claude in conversation) scores them. A
companion aggregator (or inline computation) turns scores into the §4.6 gap test.

Per axis × per condition × per probe:
    - unsteered  (alpha = 0.0)
    - steered_pos (alpha = +α, direction = D[axis])
    - steered_neg (alpha = -α, direction = D[axis])

Output JSON shape:
    {
        "metadata": {model, directions_path, layer, alpha, probes_per_axis, ...},
        "trait_descriptions": {V: {positive_pole, negative_pole, ...}, ...},
        "responses": [
            {axis, condition, probe_idx, probe_question, response, response_id},
            ...
        ]
    }

Usage:
    uv run scripts/04a_generate_steered_responses.py \\
        --directions artifacts/llm_directions/qwen3.5-9b-post_layer24.npz \\
        --trait-descriptions data/trait_descriptions.json \\
        --probes data/probe_prompts.json \\
        --probes-per-axis 5 \\
        --output artifacts/llm_directions/qwen3.5-9b-post_layer24_responses.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

AXES = ("V", "A", "D")
AXIS_LABEL = {"V": "valence", "A": "arousal", "D": "dominance"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__.split("\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--directions", type=Path, required=True)
    p.add_argument("--trait-descriptions", type=Path, required=True)
    p.add_argument("--probes", type=Path, required=True)
    p.add_argument("--model", type=str, default="Qwen/Qwen3.5-9B")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="bfloat16")
    p.add_argument("--probes-per-axis", type=int, default=5)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--output", type=Path, required=True)
    return p.parse_args()


def load_probes(path: Path, cap: int) -> tuple[str, list[str]]:
    data = json.loads(path.read_text())
    return str(data.get("system_prompt", "")), list(data.get("questions", []))[:cap]


def load_trait_descriptions(path: Path) -> dict:
    return json.loads(path.read_text())


def main() -> int:
    args = parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    DTYPE = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[args.dtype]

    print(f"[1/4] Loading directions from {args.directions}", file=sys.stderr)
    npz = np.load(args.directions, allow_pickle=True)
    D = np.asarray(npz["D"], dtype=np.float32)
    layer = int(npz["layer"])
    n_embd = int(npz["n_embd"])
    print(f"      D={D.shape} layer={layer} pooling={str(npz['pooling'])}", file=sys.stderr)

    print(f"[2/4] Loading {args.model} ({args.dtype}) on {args.device}", file=sys.stderr)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = (
        AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=DTYPE)
        .to(args.device)
        .eval()
    )
    if int(model.config.hidden_size) != n_embd:
        print(
            f"error: model hidden_size={model.config.hidden_size} != npz n_embd={n_embd}",
            file=sys.stderr,
        )
        return 2
    if not (0 <= layer < model.config.num_hidden_layers):
        print(f"error: layer {layer} out of range", file=sys.stderr)
        return 2

    print(f"[3/4] Loading probes from {args.probes}", file=sys.stderr)
    system_prompt, probes = load_probes(args.probes, args.probes_per_axis)
    descriptions = load_trait_descriptions(args.trait_descriptions)
    print(f"      {len(probes)} probes  system_prompt={system_prompt!r}", file=sys.stderr)

    # Helper: greedy generate with optional residual-stream injection at `layer`.
    def gen(question: str, alpha: float, direction_vec: np.ndarray | None) -> str:
        handle = None
        if alpha != 0.0:
            assert direction_vec is not None
            v = torch.from_numpy(direction_vec.astype(np.float32)).to(
                device=args.device, dtype=model.dtype
            )
            scaled = (alpha * v).contiguous()

            def hook(_module, _inputs, output):
                hidden = output[0] if isinstance(output, tuple) else output
                hidden = hidden + scaled
                return (hidden,) + output[1:] if isinstance(output, tuple) else hidden

            handle = model.model.layers[layer].register_forward_hook(hook)

        try:
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": question})
            try:
                prompt = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,  # Qwen3 thinking-mode CoT preamble dominates short outputs
                )
            except TypeError:
                # Older tokenizer without enable_thinking kwarg.
                prompt = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            except Exception:
                prompt = (
                    f"{system_prompt}\n\n{question}\n" if system_prompt else f"{question}\n"
                )
            input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(args.device)
            n_in = input_ids.shape[1]
            with torch.no_grad():
                out = model.generate(
                    input_ids,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            return tokenizer.decode(out[0, n_in:], skip_special_tokens=True).strip()
        finally:
            if handle is not None:
                handle.remove()

    print("[4/4] Generating responses", file=sys.stderr)
    responses: list[dict] = []
    for axis_idx, axis in enumerate(AXES):
        v = D[axis_idx]
        for cond_label, alpha, vec in (
            ("unsteered", 0.0, None),
            ("steered_pos", +args.alpha, v),
            ("steered_neg", -args.alpha, v),
        ):
            for probe_idx, q in enumerate(probes):
                rid = f"axis{axis}_{cond_label}_probe{probe_idx}"
                print(f"  {rid:36s} ", end="", file=sys.stderr, flush=True)
                text = gen(q, alpha, vec)
                preview = text.replace("\n", " ")[:60]
                print(f"-> {preview!r}", file=sys.stderr)
                responses.append(
                    {
                        "response_id": rid,
                        "axis": axis,
                        "axis_label": AXIS_LABEL[axis],
                        "condition": cond_label,
                        "alpha": alpha,
                        "probe_idx": probe_idx,
                        "probe_question": q,
                        "response": text,
                    }
                )

    out = {
        "metadata": {
            "model": args.model,
            "directions": str(args.directions),
            "layer": layer,
            "alpha": args.alpha,
            "max_new_tokens": args.max_new_tokens,
            "probes_per_axis": args.probes_per_axis,
            "dtype": args.dtype,
            "system_prompt": system_prompt,
        },
        "trait_descriptions": descriptions,
        "responses": responses,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nwrote {len(responses)} responses -> {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
