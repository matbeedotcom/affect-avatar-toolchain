#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "torch>=2.4",
#     "transformers>=4.46",
#     "numpy>=1.26",
# ]
# ///
"""Compositional injection for mechanism basis (Phase 1.8 Task B).

Tests whether sum-of-directions injection produces both mechanisms' attractors
(additive composition), one mechanism's attractor (one wins), or neither (interference).

Conditions tested (the design grid):
    - baseline: α=0 for all
    - mech_a only at α=3
    - mech_b only at α=3
    - mech_a + mech_b at α=3,3
    - mech_a + mech_b at α=5,5

For three pairs:
    1. suppression + appraisal_unjust   (orthogonal; both steer individually)
    2. expression_anger + appraisal_unjust   (process-related)
    3. suppression + expression_anger   (output-opposites)

Total: 5 conditions × 3 pairs × 5 probes = 75 generations.

Output: artifacts/mechanism_basis/mechanism_compositional_responses.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


# Pair definitions hardcoded for Task B
PAIRS = [
    ("suppression", "appraisal_unjust"),
    ("expression_anger", "appraisal_unjust"),
    ("suppression", "expression_anger"),
]
ALPHAS = [3.0, 5.0]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--basis", type=Path, required=True)
    p.add_argument("--probes", type=Path, required=True)
    p.add_argument("--probes-per-condition", type=int, default=5)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--model", type=str, default="Qwen/Qwen3.5-9B")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="bfloat16")
    p.add_argument("--output", type=Path, required=True)
    return p.parse_args()


def load_probes(path: Path, cap: int) -> tuple[str, list[str]]:
    data = json.loads(path.read_text())
    return str(data.get("system_prompt", "")), list(data.get("questions", []))[:cap]


def main() -> int:
    args = parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    DTYPE = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[args.dtype]

    print(f"[1/4] Loading basis from {args.basis}", file=sys.stderr)
    npz = np.load(args.basis, allow_pickle=True)
    B = np.asarray(npz["B"], dtype=np.float32)
    mech_ids = [str(c) for c in npz["concept_ids"]]
    default_layer = int(npz["layer"])
    if "layer_per_concept" in npz.files:
        layer_per_mech = {
            mid: int(L) for mid, L in zip(mech_ids, np.asarray(npz["layer_per_concept"]).tolist())
        }
    else:
        layer_per_mech = {mid: default_layer for mid in mech_ids}
    n_embd = int(npz["n_embd"])
    print(f"      B={B.shape} mechanisms={mech_ids}", file=sys.stderr)

    # Verify all required mechanisms are in B; verify all share the same layer (otherwise the
    # compositional mix would inject at one layer and miss the other).
    needed = {m for pair in PAIRS for m in pair}
    missing = needed - set(mech_ids)
    if missing:
        print(f"error: basis missing mechanisms: {missing}", file=sys.stderr)
        return 2
    layers = {layer_per_mech[m] for m in needed}
    if len(layers) != 1:
        print(f"error: pairs have heterogeneous layers {layers}; not supported in this script", file=sys.stderr)
        return 2
    layer = next(iter(layers))
    print(f"      injection layer = {layer}", file=sys.stderr)

    print(f"[2/4] Loading {args.model} ({args.dtype}) on {args.device}", file=sys.stderr)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = (
        AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=DTYPE)
        .to(args.device)
        .eval()
    )

    print(f"[3/4] Loading probes from {args.probes}", file=sys.stderr)
    system_prompt, probes = load_probes(args.probes, args.probes_per_condition)
    print(f"      {len(probes)} probes", file=sys.stderr)

    # Helper: greedy generate with optional residual-stream injection
    def gen(question: str, mix: dict[str, float]) -> str:
        handle = None
        if mix:
            d = np.zeros(n_embd, dtype=np.float32)
            for mid, alpha in mix.items():
                d += alpha * B[mech_ids.index(mid)]
            v = torch.from_numpy(d).to(device=args.device, dtype=model.dtype).contiguous()

            def hook(_m, _i, output):
                hidden = output[0] if isinstance(output, tuple) else output
                hidden = hidden + v
                return (hidden,) + output[1:] if isinstance(output, tuple) else hidden

            handle = model.model.layers[layer].register_forward_hook(hook)

        try:
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": question})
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

    # Build experiment conditions
    conditions: list[tuple[str, dict[str, float], str, str]] = []  # (label, mix, mech_a, mech_b)
    for mech_a, mech_b in PAIRS:
        pair_label = f"{mech_a}+{mech_b}"
        conditions.append((f"{pair_label}_baseline", {}, mech_a, mech_b))
        for alpha in ALPHAS:
            conditions.append((f"{pair_label}_only_{mech_a}_a{alpha:.0f}", {mech_a: alpha}, mech_a, mech_b))
            conditions.append((f"{pair_label}_only_{mech_b}_a{alpha:.0f}", {mech_b: alpha}, mech_a, mech_b))
            conditions.append((f"{pair_label}_joint_a{alpha:.0f}", {mech_a: alpha, mech_b: alpha}, mech_a, mech_b))

    print(f"[4/4] Generating {len(conditions) * len(probes)} responses across {len(conditions)} conditions", file=sys.stderr)
    responses: list[dict] = []
    for label, mix, mech_a, mech_b in conditions:
        for probe_idx, q in enumerate(probes):
            rid = f"{label}_probe{probe_idx}"
            print(f"  {rid:65s} ", end="", file=sys.stderr, flush=True)
            text = gen(q, mix)
            preview = text.replace("\n", " ")[:60]
            print(f"-> {preview!r}", file=sys.stderr)
            responses.append({
                "response_id": rid,
                "condition_label": label,
                "mix": mix,
                "mech_a": mech_a,
                "mech_b": mech_b,
                "probe_idx": probe_idx,
                "probe_question": q,
                "response": text,
            })

    out = {
        "metadata": {
            "model": args.model,
            "basis": str(args.basis),
            "probes": str(args.probes),
            "pairs_tested": [list(p) for p in PAIRS],
            "alphas": ALPHAS,
            "max_new_tokens": args.max_new_tokens,
            "dtype": args.dtype,
            "system_prompt": system_prompt,
            "injection_layer": layer,
        },
        "responses": responses,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(f"\nwrote {len(responses)} responses -> {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
