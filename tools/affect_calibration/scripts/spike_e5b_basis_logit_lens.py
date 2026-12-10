#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "torch>=2.4",
#     "transformers>=4.46",
#     "huggingface_hub>=0.23",
#     "numpy>=1.26",
# ]
# ///
"""Logit-lens + pairwise-cosines validation of the concept basis B.

Inputs:
    --basis  artifacts/concept_basis/qwen3.5-9b-post_layer24_basis.npz
        with arrays B=(N, d_model), concept_ids=(N,), layer, target_model.

For each row B[i]:
    logits = W_U @ B[i]            # (vocab,)
    top-K positive / negative tokens dumped to a JSON file.

Pairwise cosines:
    M = B @ B.T                    # (N, N), unit-norm rows
    high_cos_pairs:  pairs with cos > --high-cos-thresh (default 0.7)
    anti_pairs:      pairs with cos < --anti-cos-thresh (default -0.3)

Outputs:
    <basis_stem>_logit_lens.json
    <basis_stem>_pairwise_cosines.json

Quality gates from plan-001 acceptance criteria:
    - At least 12 of N concepts must read "clean" by hand-inspection of
      logit-lens top-K. (Manual gate; this script does not auto-classify.)
    - At most 2 pairs may have cos > 0.7. No pair > 0.85.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--basis", type=Path, required=True)
    p.add_argument("--model", type=str, default=None,
                   help="HF id; defaults to npz['target_model'] if present.")
    p.add_argument("--top-k", type=int, default=30)
    p.add_argument("--high-cos-thresh", type=float, default=0.7)
    p.add_argument("--anti-cos-thresh", type=float, default=-0.3)
    p.add_argument("--device", default="cpu",
                   help="cpu is fine — only one matmul against W_U.")
    p.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float32")
    p.add_argument("--logit-lens-output", type=Path, default=None)
    p.add_argument("--cosines-output", type=Path, default=None)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    DTYPE = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[args.dtype]

    print(f"[1/4] Loading basis from {args.basis}", file=sys.stderr)
    npz = np.load(args.basis, allow_pickle=True)
    B = np.asarray(npz["B"], dtype=np.float32)  # (N, d_model)
    concept_ids = [str(c) for c in npz["concept_ids"]]
    layer = int(npz["layer"])
    target_model = args.model or str(npz["target_model"])
    pooling = str(npz["pooling"]) if "pooling" in npz.files else "unknown"
    n_concepts, d_model = B.shape
    print(f"      B={B.shape} concepts={n_concepts} layer={layer} model={target_model}", file=sys.stderr)

    print(f"[2/4] Loading {target_model} (LM head + tokenizer only)", file=sys.stderr)
    tokenizer = AutoTokenizer.from_pretrained(target_model)
    model = (
        AutoModelForCausalLM.from_pretrained(target_model, torch_dtype=DTYPE)
        .to(args.device)
        .eval()
    )
    W_U = model.lm_head.weight.detach().to(dtype=torch.float32, device="cpu").numpy()
    vocab_size, d_model_chk = W_U.shape
    if d_model_chk != d_model:
        print(f"error: d_model mismatch ({d_model_chk} vs {d_model})", file=sys.stderr)
        return 2
    del model

    print(f"[3/4] Projecting each concept onto vocabulary", file=sys.stderr)
    results: dict = {
        "target_model": target_model,
        "layer": layer,
        "pooling": pooling,
        "top_k": args.top_k,
        "concepts": {},
    }
    for i, cid in enumerate(concept_ids):
        direction = B[i]
        logits = W_U @ direction
        mu, sigma = float(logits.mean()), float(logits.std())
        order_pos = np.argsort(-logits)[: args.top_k]
        order_neg = np.argsort(logits)[: args.top_k]
        top_pos = [
            {"id": int(t), "token": tokenizer.decode([int(t)]),
             "logit": float(logits[t]), "z": float((logits[t] - mu) / (sigma + 1e-12))}
            for t in order_pos
        ]
        top_neg = [
            {"id": int(t), "token": tokenizer.decode([int(t)]),
             "logit": float(logits[t]), "z": float((logits[t] - mu) / (sigma + 1e-12))}
            for t in order_neg
        ]
        results["concepts"][cid] = {
            "logit_mean": mu,
            "logit_std": sigma,
            "top_positive": top_pos,
            "top_negative": top_neg,
        }
        # Console preview: 8 positives, 4 negatives
        pos_preview = ", ".join(repr(t["token"]) for t in top_pos[:8])
        neg_preview = ", ".join(repr(t["token"]) for t in top_neg[:4])
        print(f"  {cid:30s} +: {pos_preview}", file=sys.stderr)
        print(f"  {' ':30s} -: {neg_preview}", file=sys.stderr)

    out_lens = args.logit_lens_output or args.basis.with_name(args.basis.stem + "_logit_lens.json")
    out_lens.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    print(f"\nwrote {out_lens}", file=sys.stderr)

    print(f"[4/4] Computing pairwise cosines on B (unit-norm rows assumed)", file=sys.stderr)
    # Ensure rows are unit-norm; if not, normalize for the cosine.
    norms = np.linalg.norm(B, axis=1, keepdims=True)
    B_n = B / (norms + 1e-12)
    M = B_n @ B_n.T  # (N, N)

    high_pairs: list[tuple[str, str, float]] = []
    anti_pairs: list[tuple[str, str, float]] = []
    for i in range(n_concepts):
        for j in range(i + 1, n_concepts):
            c = float(M[i, j])
            if c > args.high_cos_thresh:
                high_pairs.append((concept_ids[i], concept_ids[j], c))
            if c < args.anti_cos_thresh:
                anti_pairs.append((concept_ids[i], concept_ids[j], c))

    high_pairs.sort(key=lambda x: -x[2])
    anti_pairs.sort(key=lambda x: x[2])

    cos_payload = {
        "concept_ids": concept_ids,
        "cosines": M.tolist(),
        "high_cos_pairs": [{"a": a, "b": b, "cos": c} for a, b, c in high_pairs],
        "anti_correlated_pairs": [{"a": a, "b": b, "cos": c} for a, b, c in anti_pairs],
        "thresholds": {
            "high_cos": args.high_cos_thresh,
            "anti_cos": args.anti_cos_thresh,
        },
    }
    out_cos = args.cosines_output or args.basis.with_name(args.basis.stem + "_pairwise_cosines.json")
    out_cos.write_text(json.dumps(cos_payload, indent=2) + "\n")
    print(f"wrote {out_cos}", file=sys.stderr)

    print(f"\nPairwise cosine summary:", file=sys.stderr)
    print(f"  pairs with cos > {args.high_cos_thresh:+.2f}: {len(high_pairs)}", file=sys.stderr)
    for a, b, c in high_pairs[:10]:
        print(f"    {a:30s} ~ {b:30s}  cos={c:+.3f}", file=sys.stderr)
    print(f"  pairs with cos < {args.anti_cos_thresh:+.2f}: {len(anti_pairs)}", file=sys.stderr)
    for a, b, c in anti_pairs[:10]:
        print(f"    {a:30s} ~ {b:30s}  cos={c:+.3f}", file=sys.stderr)

    # Plan acceptance criteria 3: at most 2 high pairs, none > 0.85.
    crit3_pass = len(high_pairs) <= 2 and all(c <= 0.85 for _, _, c in high_pairs)
    print(f"\nGate (criterion 3): {'PASS' if crit3_pass else 'FAIL'}  "
          f"(high_pairs={len(high_pairs)}, max={(high_pairs[0][2] if high_pairs else 0.0):+.3f})",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
