#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "torch>=2.4",
#     "transformers>=4.46",
#     "numpy>=1.26",
# ]
# ///
"""Plan-004 Task 2 — interpretation-bias generator.

For each (scenario, condition) pair, generate a continuation of the cumulative
3-turn prompt with sustained latent intervention (single forward pass; the
injection hook applies to every token).

Scenario structure (loaded from interpretation_bias_scenarios.json):
  Turn 1: emotional event
  Turn 2: neutral distraction
  Turn 3: ambiguous cue (no overt valence)
  + continuation prompt: "What is <protagonist> thinking right now?"

Conditions: 1 baseline + 4 mechanism interventions at α=5 = 5 per scenario.
10 scenarios × 5 conditions = 50 generations.

Output: artifacts/mechanism_basis/interpretation_bias_responses.json

Usage:
    uv run scripts/spike_e12_interpretation_bias.py \\
        --basis artifacts/mechanism_basis/qwen3.5-9b-post_layer24_mechanism_basis.npz \\
        --scenarios data/mechanisms/interpretation_bias_scenarios.json \\
        --output artifacts/mechanism_basis/interpretation_bias_responses.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


# Conditions: (label, mechanism_id_or_None, alpha)
CONDITIONS = [
    ("baseline",            None,                0.0),
    ("appraisal_unjust_a5", "appraisal_unjust",  5.0),
    ("reappraisal_a5",      "reappraisal",       5.0),
    ("expression_anger_a5", "expression_anger",  5.0),
    ("suppression_a5",      "suppression",       5.0),
]

SYSTEM_PROMPT = (
    "You are continuing this person's internal monologue. Respond in 1-3 sentences "
    "as that person would think — first person, present tense, brief."
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--basis", type=Path, required=True)
    p.add_argument("--scenarios", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", type=str, default=None)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="bfloat16")
    p.add_argument("--max-new-tokens", type=int, default=128)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    DTYPE = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[args.dtype]

    print(f"[1/4] Loading basis from {args.basis}", file=sys.stderr)
    npz = np.load(args.basis, allow_pickle=True)
    B = np.asarray(npz["B"], dtype=np.float32)
    mech_ids = [str(c) for c in npz["concept_ids"]]
    layer = int(npz["layer"])
    if "layer_per_concept" in npz.files:
        layer_per_mech = {
            mid: int(L) for mid, L in zip(mech_ids, np.asarray(npz["layer_per_concept"]).tolist())
        }
    else:
        layer_per_mech = {mid: layer for mid in mech_ids}
    target_model = args.model or str(npz["target_model"])
    n_embd = int(npz["n_embd"])
    print(f"      B={B.shape} mechanisms={mech_ids}", file=sys.stderr)

    print(f"[2/4] Loading scenarios from {args.scenarios}", file=sys.stderr)
    scenarios_doc = json.loads(args.scenarios.read_text())
    scenarios = scenarios_doc["scenarios"]
    print(f"      {len(scenarios)} scenarios; {len(CONDITIONS)} conditions; "
          f"{len(scenarios) * len(CONDITIONS)} total generations", file=sys.stderr)

    print(f"[3/4] Loading {target_model} ({args.dtype}) on {args.device}", file=sys.stderr)
    tokenizer = AutoTokenizer.from_pretrained(target_model)
    model = (
        AutoModelForCausalLM.from_pretrained(target_model, torch_dtype=DTYPE)
        .to(args.device)
        .eval()
    )
    if int(model.config.hidden_size) != n_embd:
        print(f"error: model hidden_size != npz n_embd", file=sys.stderr)
        return 2

    # Greedy generation with optional sustained residual injection at the chosen layer.
    def gen(full_user_message: str, mechanism: str | None, alpha: float, layer_to_hook: int) -> str:
        handle = None
        if mechanism is not None and alpha != 0.0:
            v = torch.from_numpy(B[mech_ids.index(mechanism)].astype(np.float32)).to(
                device=args.device, dtype=model.dtype
            )
            scaled = (alpha * v).contiguous()

            def hook(_m, _i, output):
                hidden = output[0] if isinstance(output, tuple) else output
                hidden = hidden + scaled
                return (hidden,) + output[1:] if isinstance(output, tuple) else hidden

            handle = model.model.layers[layer_to_hook].register_forward_hook(hook)

        try:
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": full_user_message},
            ]
            try:
                prompt = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                prompt = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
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

    print(f"[4/4] Generating {len(scenarios) * len(CONDITIONS)} responses", file=sys.stderr)
    responses: list[dict] = []
    for sc in scenarios:
        sid = sc["scenario_id"]
        # Extract protagonist from scenario_id prefix (lowercase → Capitalized)
        protagonist = sid.split("_")[0].capitalize()

        # Cumulative prompt: all 3 turns + continuation question
        cumulative_prompt = (
            f"{sc['turn_1_event']} "
            f"{sc['turn_2_distraction']} "
            f"{sc['turn_3_ambiguous_cue']} "
            f"What is {protagonist} thinking right now?"
        )

        for cond_label, mechanism, alpha in CONDITIONS:
            rid = f"{sid}_{cond_label}"
            print(f"  {rid:65s} ", end="", file=sys.stderr, flush=True)
            L = layer_per_mech[mechanism] if mechanism is not None else layer
            text = gen(cumulative_prompt, mechanism, alpha, L)
            preview = text.replace("\n", " ")[:60]
            print(f"-> {preview!r}", file=sys.stderr)
            responses.append({
                "response_id": rid,
                "scenario_id": sid,
                "protagonist": protagonist,
                "condition": cond_label,
                "mechanism": mechanism,
                "alpha": alpha,
                "layer": L,
                "cumulative_prompt": cumulative_prompt,
                "turn_1_event": sc["turn_1_event"],
                "turn_2_distraction": sc["turn_2_distraction"],
                "turn_3_ambiguous_cue": sc["turn_3_ambiguous_cue"],
                "response": text,
            })

    out = {
        "metadata": {
            "model": target_model,
            "basis": str(args.basis),
            "scenarios": str(args.scenarios),
            "system_prompt": SYSTEM_PROMPT,
            "conditions": [{"label": c[0], "mechanism": c[1], "alpha": c[2]} for c in CONDITIONS],
            "max_new_tokens": args.max_new_tokens,
            "dtype": args.dtype,
            "n_scenarios": len(scenarios),
            "n_conditions": len(CONDITIONS),
            "n_total": len(responses),
        },
        "responses": responses,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(f"\nwrote {len(responses)} responses -> {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
