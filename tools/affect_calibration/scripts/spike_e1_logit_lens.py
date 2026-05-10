#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "torch>=2.4",
#     "transformers>=4.46",
#     "numpy>=1.26",
# ]
# ///
"""Logit-lens validation of SAE-derived V/A/D directions.

Prompt-free, generation-free semantic test. For each axis direction
D[axis] (shape d_model), project through the model's unembedding matrix
W_U (shape vocab_size × d_model) to get a per-vocabulary score:

    logits = D[axis] @ W_U.T          # shape (vocab_size,)

Top-K positive-logit tokens are what the +α direction promotes.
Top-K negative-logit tokens are what the -α direction promotes (== what +α
suppresses). If the direction is semantically real, those token sets should
read as a coherent affect cluster (e.g. V+ → 'happy', 'grateful', 'lovely').

This isolates the direction's content from any prompt, persona, RLHF prior,
or decoding strategy. If the direction looks coherent here but doesn't
behaviorally validate via 04_validate_pipeline.py, the problem is elsewhere
(α too low, persona dominance, attractor lock-in). If the direction looks
incoherent here, the SAE feature aggregation is producing noise.

Note: the direction was extracted at layer L (e.g. 24), but W_U reads layer
N-1 (last). A strict logit lens would propagate the direction through the
intervening layers; this script does the SIMPLE projection. That's a known
upper bound on noise — if the simple projection is coherent, the strict
version is at-least-as coherent. If the simple projection is incoherent,
the direction may still survive the upper layers.

Usage:
    uv run scripts/spike_e1_logit_lens.py \\
        --directions artifacts/llm_directions/qwen3.5-9b-post_layer24.npz \\
        --top-k 30
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--directions", type=Path, required=True)
    p.add_argument(
        "--model", type=str, default=None,
        help="HF id; defaults to npz['target_model'] if present."
    )
    p.add_argument("--top-k", type=int, default=30)
    p.add_argument("--device", type=str, default="cpu",
                   help="cpu is fine — only one matmul against W_U.")
    p.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float32")
    p.add_argument("--output", type=Path, default=None,
                   help="Optional JSON output path; defaults to alongside the .npz.")
    args = p.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    DTYPE = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[args.dtype]

    print(f"[1/3] Loading directions from {args.directions}", file=sys.stderr)
    npz = np.load(args.directions, allow_pickle=True)
    D = np.asarray(npz["D"], dtype=np.float32)  # (3, d_model)
    axes = list(npz["axes"])
    target_model = args.model or str(npz["target_model"])
    layer = int(npz["layer"])
    print(f"      D={D.shape} axes={axes} layer={layer} target={target_model}", file=sys.stderr)

    print(f"[2/3] Loading {target_model} (need only the LM head + tokenizer)", file=sys.stderr)
    tokenizer = AutoTokenizer.from_pretrained(target_model)
    model = AutoModelForCausalLM.from_pretrained(target_model, torch_dtype=DTYPE).to(args.device).eval()

    # Unembedding matrix: lm_head.weight has shape (vocab_size, d_model)
    W_U = model.lm_head.weight.detach().to(dtype=torch.float32, device="cpu").numpy()
    vocab_size, d_model = W_U.shape
    print(f"      W_U={W_U.shape} (vocab_size, d_model)", file=sys.stderr)
    if d_model != D.shape[1]:
        print(f"error: d_model mismatch ({d_model} vs {D.shape[1]})", file=sys.stderr)
        return 2

    # Free model weights — we only needed lm_head
    del model

    print(f"[3/3] Projecting each axis onto vocabulary", file=sys.stderr)
    results: dict = {"target_model": target_model, "layer": layer, "axes": {}}
    for i, axis in enumerate(axes):
        direction = D[i]                              # (d_model,)
        logits = W_U @ direction                      # (vocab_size,)
        # Normalize for interpretability: how many σ above/below mean?
        mu, sigma = float(logits.mean()), float(logits.std())

        order_pos = np.argsort(-logits)[: args.top_k]
        order_neg = np.argsort(logits)[: args.top_k]

        pos_tokens = [(int(t), tokenizer.decode([int(t)]), float(logits[t]), float((logits[t] - mu) / sigma))
                      for t in order_pos]
        neg_tokens = [(int(t), tokenizer.decode([int(t)]), float(logits[t]), float((logits[t] - mu) / sigma))
                      for t in order_neg]

        results["axes"][axis] = {
            "logit_mean": mu,
            "logit_std": sigma,
            "top_positive": [{"id": tid, "token": tok, "logit": l, "z": z} for tid, tok, l, z in pos_tokens],
            "top_negative": [{"id": tid, "token": tok, "logit": l, "z": z} for tid, tok, l, z in neg_tokens],
        }

        print(f"\n=== axis {axis} (layer {layer} direction → vocab) ===", file=sys.stderr)
        print(f"  logit μ={mu:+.3f}  σ={sigma:.3f}", file=sys.stderr)
        print(f"\n  TOP {args.top_k} positive (what +α promotes):", file=sys.stderr)
        for tid, tok, l, z in pos_tokens:
            print(f"    {l:+.3f} (z={z:+.2f})  {tok!r}", file=sys.stderr)
        print(f"\n  TOP {args.top_k} negative (what -α promotes):", file=sys.stderr)
        for tid, tok, l, z in neg_tokens:
            print(f"    {l:+.3f} (z={z:+.2f})  {tok!r}", file=sys.stderr)

    # Output
    out_path = args.output or args.directions.with_name(args.directions.stem + "_logit_lens.json")
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nwrote {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
