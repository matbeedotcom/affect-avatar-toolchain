#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "torch>=2.4",
#     "transformers>=4.46",
#     "numpy>=1.26",
# ]
# ///
"""Steered-response generator for the multidim affect concept basis.

Counterpart to 04a_generate_steered_responses.py, re-pointed at a concept basis
(N rows of unit-norm directions) rather than a 3-axis V/A/D direction set.

For each (concept, alpha) combination, runs greedy generation on each probe
question with `alpha · B[concept]` injected into the residual stream at the
basis's training layer. Unlike V/A/D steering we test only +alpha — the
"opposite of rage" direction has no clean attractor target.

Output JSON shape:
    {
        "metadata": {...},
        "concept_descriptions": {<from concept_list.json, indexed by concept id>},
        "responses": [
            {
                "response_id": "<concept>_alpha<N>_probe<I>",
                "concept": "<id>",
                "alpha": <float>,
                "layer": <int>,
                "probe_idx": <int>,
                "probe_question": "<text>",
                "response": "<generated text>"
            },
            ...
        ]
    }

Usage:
    uv run scripts/04b_generate_concept_steered_responses.py \\
        --basis artifacts/concept_basis/qwen3.5-9b-post_layer24_basis.npz \\
        --concept-list data/concepts/concept_list.json \\
        --probes data/probe_prompts_npc.json \\
        --concepts rage_profanity,warmth_charity,urgency_imperative,deference_hedging,passive_aggressive \\
        --alphas 0,1,3,5 \\
        --output artifacts/concept_basis/concept_steering_responses.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__.split("\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--basis", type=Path, required=True,
                   help="Concept basis npz (B, concept_ids, layer or layer_per_concept).")
    p.add_argument("--concept-list", type=Path, required=True,
                   help="data/concepts/concept_list.json — for descriptions in the output.")
    p.add_argument("--probes", type=Path, required=True,
                   help="JSON with {system_prompt, questions} — same shape as 04a probes.")
    p.add_argument("--concepts", type=str, required=True,
                   help="Comma-separated concept ids to test (must be in basis).")
    p.add_argument("--alphas", type=str, default="0,1,3,5",
                   help="Comma-separated alphas. 0 = unsteered baseline.")
    p.add_argument("--probes-per-concept", type=int, default=5)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--model", type=str, default="Qwen/Qwen3.5-9B")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="bfloat16")
    p.add_argument("--output", type=Path, required=True)
    return p.parse_args()


def load_probes(path: Path, cap: int) -> tuple[str, list[str]]:
    data = json.loads(path.read_text())
    return str(data.get("system_prompt", "")), list(data.get("questions", []))[:cap]


def load_concept_list(path: Path) -> dict[str, dict]:
    d = json.loads(path.read_text())
    return {c["id"]: c for c in d["concepts"]}


def main() -> int:
    args = parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    DTYPE = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[args.dtype]

    print(f"[1/5] Loading basis from {args.basis}", file=sys.stderr)
    npz = np.load(args.basis, allow_pickle=True)
    B = np.asarray(npz["B"], dtype=np.float32)            # (N, d_model)
    concept_ids = [str(c) for c in npz["concept_ids"]]
    default_layer = int(npz["layer"])
    n_embd = int(npz["n_embd"])
    if "layer_per_concept" in npz.files:
        layer_per_concept = {
            cid: int(L) for cid, L in zip(concept_ids, np.asarray(npz["layer_per_concept"]).tolist())
        }
    else:
        layer_per_concept = {cid: default_layer for cid in concept_ids}
    print(f"      B={B.shape} default_layer={default_layer} concepts={len(concept_ids)}", file=sys.stderr)

    selected = [c.strip() for c in args.concepts.split(",") if c.strip()]
    unknown = [c for c in selected if c not in concept_ids]
    if unknown:
        print(f"error: unknown concept(s): {unknown}\n  available: {concept_ids}", file=sys.stderr)
        return 2
    alphas = [float(a.strip()) for a in args.alphas.split(",")]
    print(f"      selected concepts: {selected}", file=sys.stderr)
    print(f"      alphas: {alphas}", file=sys.stderr)

    print(f"[2/5] Loading {args.model} ({args.dtype}) on {args.device}", file=sys.stderr)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = (
        AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=DTYPE)
        .to(args.device)
        .eval()
    )
    if int(model.config.hidden_size) != n_embd:
        print(f"error: model hidden_size={model.config.hidden_size} != npz n_embd={n_embd}", file=sys.stderr)
        return 2

    print(f"[3/5] Loading probes from {args.probes}", file=sys.stderr)
    system_prompt, probes = load_probes(args.probes, args.probes_per_concept)
    concepts = load_concept_list(args.concept_list)
    print(f"      {len(probes)} probes; system_prompt={system_prompt[:60]!r}...", file=sys.stderr)

    # Helper: greedy generate with optional residual-stream injection at the chosen layer.
    def gen(question: str, alpha: float, direction_vec: np.ndarray | None, layer: int) -> str:
        handle = None
        if alpha != 0.0 and direction_vec is not None:
            v = torch.from_numpy(direction_vec.astype(np.float32)).to(
                device=args.device, dtype=model.dtype
            )
            scaled = (alpha * v).contiguous()

            def hook(_m, _i, output):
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

    print(f"[4/5] Generating {len(selected) * len(alphas) * len(probes)} responses", file=sys.stderr)
    responses: list[dict] = []
    for cid in selected:
        cidx = concept_ids.index(cid)
        v = B[cidx]
        L = layer_per_concept[cid]
        for alpha in alphas:
            for probe_idx, q in enumerate(probes):
                rid = f"{cid}_alpha{alpha:.0f}_probe{probe_idx}"
                print(f"  {rid:50s} ", end="", file=sys.stderr, flush=True)
                text = gen(q, alpha, v, L)
                preview = text.replace("\n", " ")[:60]
                print(f"-> {preview!r}", file=sys.stderr)
                responses.append({
                    "response_id": rid,
                    "concept": cid,
                    "alpha": alpha,
                    "layer": L,
                    "probe_idx": probe_idx,
                    "probe_question": q,
                    "response": text,
                })

    print(f"[5/5] Writing artifact", file=sys.stderr)
    out = {
        "metadata": {
            "model": args.model,
            "basis": str(args.basis),
            "concept_list": str(args.concept_list),
            "probes": str(args.probes),
            "alphas": alphas,
            "probes_per_concept": args.probes_per_concept,
            "max_new_tokens": args.max_new_tokens,
            "dtype": args.dtype,
            "system_prompt": system_prompt,
            "concepts_tested": selected,
            "layer_per_concept": {cid: layer_per_concept[cid] for cid in selected},
        },
        "concept_descriptions": {cid: concepts[cid] for cid in selected if cid in concepts},
        "responses": responses,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {len(responses)} responses -> {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
