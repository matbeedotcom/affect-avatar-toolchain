#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "torch>=2.4",
#     "transformers>=4.46",
#     "huggingface_hub>=0.23",
#     "numpy>=1.26",
#     "scikit-learn>=1.5",
# ]
# ///
"""Cross-domain transfer test (Phase 1.8 Task D, Tier 2 evidence).

For each mechanism, capture mean-pool residuals at L24 for 36 driving-domain
holdout texts (6 per mechanism). Compute s = h · B[mech] for each (text, mech).

Per-mechanism evaluation:
    positives = the 6 texts labeled with this mechanism
    negatives = 6 texts sampled from OTHER mechanisms' positives (label-leak-safe)
    metrics:
        - mean(s | positive) − mean(s | negative)  → discriminability stat
        - ROC-AUC                                   → ranking metric
        - accuracy with threshold = median(s)       → balanced binary accuracy

Tier 2 acceptance: ≥3/6 mechanisms with ROC-AUC ≥ 0.65 on driving-domain holdout.

Output: artifacts/mechanism_basis/mechanism_tier2_results.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--basis", type=Path, required=True)
    p.add_argument("--holdout", type=Path, required=True)
    p.add_argument("--model", type=str, default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="bfloat16")
    p.add_argument("--max-tokens-per-text", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", type=Path, required=True)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from sklearn.metrics import roc_auc_score

    DTYPE = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[args.dtype]

    print(f"[1/4] Loading basis from {args.basis}", file=sys.stderr)
    npz = np.load(args.basis, allow_pickle=True)
    B = np.asarray(npz["B"], dtype=np.float32)
    mech_ids = [str(c) for c in npz["concept_ids"]]
    target_model = args.model or str(npz["target_model"])
    if "layer_per_concept" in npz.files:
        layer_per_mech = {
            mid: int(L) for mid, L in zip(mech_ids, np.asarray(npz["layer_per_concept"]).tolist())
        }
    else:
        layer_per_mech = {mid: int(npz["layer"]) for mid in mech_ids}
    layers_used = sorted(set(layer_per_mech.values()))
    print(f"      B={B.shape} mechanisms={mech_ids}", file=sys.stderr)

    print(f"[2/4] Loading holdout from {args.holdout}", file=sys.stderr)
    holdout = json.loads(args.holdout.read_text())
    examples = holdout["examples"]
    # Verify all mechanisms in basis are in holdout
    missing = [m for m in mech_ids if m not in examples]
    if missing:
        print(f"warning: holdout missing mechanisms {missing}; their AUC will be skipped", file=sys.stderr)

    # Flatten: list of (mech_label, text)
    flat: list[tuple[str, str]] = []
    for mech, texts in examples.items():
        for t in texts:
            flat.append((mech, t))
    print(f"      {len(flat)} holdout texts across {len(examples)} mechanisms", file=sys.stderr)

    print(f"[3/4] Loading {target_model} ({args.dtype}) on {args.device}", file=sys.stderr)
    tokenizer = AutoTokenizer.from_pretrained(target_model)
    model = (
        AutoModelForCausalLM.from_pretrained(target_model, torch_dtype=DTYPE)
        .to(args.device)
        .eval()
    )

    # Capture residuals at all needed layers
    captured: dict[int, "torch.Tensor"] = {}
    def make_hook(L: int):
        def hook(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            captured[L] = h.detach()
        return hook
    handles = [model.model.layers[L].register_forward_hook(make_hook(L)) for L in layers_used]

    h_per_layer: dict[int, list[np.ndarray]] = {L: [] for L in layers_used}
    t0 = time.perf_counter()
    try:
        for i, (mech, text) in enumerate(flat):
            inp = tokenizer(text, return_tensors="pt", truncation=True, max_length=args.max_tokens_per_text).to(args.device)
            with torch.no_grad():
                model(**inp)
            for L in layers_used:
                h_per_layer[L].append(captured[L][0].float().mean(dim=0).cpu().numpy())
            if (i + 1) % 12 == 0 or i == len(flat) - 1:
                print(f"      [{i+1}/{len(flat)}] elapsed={time.perf_counter()-t0:.1f}s", file=sys.stderr)
    finally:
        for h in handles:
            h.remove()
    del model
    import gc; gc.collect()
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()

    # Stack per-layer arrays
    H_per_layer = {L: np.stack(h_per_layer[L], axis=0) for L in layers_used}  # each (n_holdout, d_model)
    flat_mech = [m for m, _ in flat]

    print(f"[4/4] Computing per-mechanism transfer stats", file=sys.stderr)
    rng = np.random.default_rng(args.seed)
    per_mech_results: dict[str, dict] = {}
    for i, mid in enumerate(mech_ids):
        if mid not in examples:
            continue
        L = layer_per_mech[mid]
        # s = h · B[i] for every holdout text
        s = H_per_layer[L] @ B[i]  # (n_holdout,)

        # Positives = indices labeled with this mechanism
        pos_idx = np.array([j for j, m in enumerate(flat_mech) if m == mid])
        # Negatives = randomly sample 6 indices from other mechanisms (balanced)
        other_idx = np.array([j for j, m in enumerate(flat_mech) if m != mid])
        neg_idx = rng.choice(other_idx, size=len(pos_idx), replace=False)

        s_pos = s[pos_idx]
        s_neg = s[neg_idx]

        # AUC
        y_true = np.concatenate([np.ones(len(s_pos)), np.zeros(len(s_neg))])
        y_score = np.concatenate([s_pos, s_neg])
        auc = float(roc_auc_score(y_true, y_score))

        # Threshold-free mean diff
        mean_diff = float(s_pos.mean() - s_neg.mean())

        # Accuracy with threshold = median of all 12 scores
        thresh = float(np.median(y_score))
        preds = (y_score > thresh).astype(np.int32)
        acc = float((preds == y_true).mean())

        per_mech_results[mid] = {
            "n_pos": int(len(pos_idx)),
            "n_neg": int(len(neg_idx)),
            "auc": auc,
            "mean_diff": mean_diff,
            "accuracy_at_median": acc,
            "s_pos_mean": float(s_pos.mean()),
            "s_pos_std": float(s_pos.std(ddof=1)),
            "s_neg_mean": float(s_neg.mean()),
            "s_neg_std": float(s_neg.std(ddof=1)),
        }

    # Console report
    print("\nPer-mechanism transfer to driving domain:", file=sys.stderr)
    print(f"  {'mechanism':25s}  {'AUC':>5s}  {'mean Δ':>7s}  {'acc@med':>8s}  {'s_pos':>10s}  {'s_neg':>10s}", file=sys.stderr)
    n_pass_065 = 0
    n_pass_075 = 0
    for mid in mech_ids:
        if mid not in per_mech_results:
            continue
        r = per_mech_results[mid]
        flag_065 = "✓" if r["auc"] >= 0.65 else " "
        flag_075 = "✓" if r["auc"] >= 0.75 else " "
        print(f"  {mid:25s}  {r['auc']:.3f}  {r['mean_diff']:+7.3f}  {r['accuracy_at_median']:.3f}  "
              f"{r['s_pos_mean']:>+6.2f}±{r['s_pos_std']:.2f}  {r['s_neg_mean']:>+6.2f}±{r['s_neg_std']:.2f}  "
              f"{flag_065}{flag_075}", file=sys.stderr)
        if r["auc"] >= 0.65:
            n_pass_065 += 1
        if r["auc"] >= 0.75:
            n_pass_075 += 1

    print(f"\nGate (Tier 2): {n_pass_065}/{len(per_mech_results)} mechanisms with AUC ≥ 0.65 (target: ≥3/6) → "
          f"{'PASS' if n_pass_065 >= 3 else 'FAIL'}", file=sys.stderr)
    print(f"Stronger:     {n_pass_075}/{len(per_mech_results)} with AUC ≥ 0.75 (stretch target: ≥4/6) → "
          f"{'PASS' if n_pass_075 >= 4 else 'NOT MET'}", file=sys.stderr)

    payload = {
        "metadata": {
            "target_model": target_model,
            "basis": str(args.basis),
            "holdout": str(args.holdout),
            "n_per_mechanism": holdout.get("n_per_mechanism"),
            "seed": args.seed,
        },
        "mechanism_ids": mech_ids,
        "per_mechanism": per_mech_results,
        "summary": {
            "n_pass_auc_065": n_pass_065,
            "n_pass_auc_075": n_pass_075,
            "tier2_gate_pass": bool(n_pass_065 >= 3),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nwrote {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
