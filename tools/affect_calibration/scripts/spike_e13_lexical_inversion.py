#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "torch>=2.4",
#     "transformers>=4.46",
#     "huggingface_hub>=0.23",
#     "numpy>=1.26",
#     "scipy>=1.13",
# ]
# ///
"""Lexical-inversion ablation (QA-001 round-2 Q1, strategic-priority #1).

For each mechanism, hand-authored pairs share high lexical overlap but express
OPPOSITE mechanism content. We forward each text through Qwen3.5-9B at L24,
mean-pool, project onto B[mechanism]:
    s_pos = h_pos · B[mech]
    s_inv = h_inv · B[mech]
    diff  = s_pos − s_inv

Aggregate per mechanism: mean(diff), paired one-sided t-test (H0: diff ≤ 0).

Acceptance: mechanism survives the ablation iff mean(diff) > 0 with p < 0.05
(probe assigns positive higher than inverted despite shared lexical content).

Output: artifacts/mechanism_basis/lexical_inversion_results.json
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
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--model", type=str, default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="bfloat16")
    p.add_argument("--max-tokens-per-text", type=int, default=128)
    p.add_argument("--output", type=Path, required=True)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from scipy import stats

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
    print(f"      B={B.shape}; mechanisms={mech_ids}", file=sys.stderr)

    print(f"[2/4] Loading pairs from {args.pairs}", file=sys.stderr)
    pairs_doc = json.loads(args.pairs.read_text())
    pairs_per_mech: dict[str, list[dict]] = pairs_doc["pairs"]
    n_pairs_total = sum(len(v) for v in pairs_per_mech.values())
    print(f"      {len(pairs_per_mech)} mechanisms, {n_pairs_total} pairs total "
          f"({n_pairs_total * 2} forward passes)", file=sys.stderr)

    # Verify all mechanisms in pairs are in basis
    missing = [m for m in pairs_per_mech if m not in mech_ids]
    if missing:
        print(f"warning: pairs file has mechanisms not in basis: {missing}", file=sys.stderr)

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

    def project(text: str, mech: str) -> float:
        L = layer_per_mech[mech]
        inp = tokenizer(text, return_tensors="pt", truncation=True, max_length=args.max_tokens_per_text).to(args.device)
        with torch.no_grad():
            model(**inp)
        h = captured[L][0].float().mean(dim=0).cpu().numpy()
        i = mech_ids.index(mech)
        return float(h @ B[i])

    print(f"[4/4] Projecting and computing per-mechanism diffs", file=sys.stderr)
    t0 = time.perf_counter()
    per_mech_results: dict = {}
    for mech, pairs in pairs_per_mech.items():
        if mech not in mech_ids:
            continue
        diffs = []
        s_pos_list = []
        s_inv_list = []
        per_pair = []
        for pair in pairs:
            s_pos = project(pair["positive"], mech)
            s_inv = project(pair["inverted"], mech)
            diffs.append(s_pos - s_inv)
            s_pos_list.append(s_pos)
            s_inv_list.append(s_inv)
            per_pair.append({
                "positive": pair["positive"],
                "inverted": pair["inverted"],
                "s_pos": s_pos,
                "s_inv": s_inv,
                "diff": s_pos - s_inv,
            })

        diffs = np.array(diffs)
        # one-sided paired t-test: H0: diff ≤ 0; H1: diff > 0
        result = stats.ttest_1samp(diffs, 0.0, alternative="greater")
        # Sign test count
        n_positive_diff = int((diffs > 0).sum())
        n_total = len(diffs)

        per_mech_results[mech] = {
            "n_pairs": n_total,
            "mean_s_pos": float(np.mean(s_pos_list)),
            "mean_s_inv": float(np.mean(s_inv_list)),
            "mean_diff": float(diffs.mean()),
            "std_diff": float(diffs.std(ddof=1)),
            "t_stat": float(result.statistic),
            "p_one_sided_gt": float(result.pvalue),
            "n_positive_diffs": n_positive_diff,
            "sign_consistency": f"{n_positive_diff}/{n_total}",
            "per_pair": per_pair,
        }

        print(f"  {mech:25s} mean_pos={np.mean(s_pos_list):+8.3f}  "
              f"mean_inv={np.mean(s_inv_list):+8.3f}  "
              f"mean_diff={diffs.mean():+7.3f}  "
              f"sign={n_positive_diff}/{n_total}  "
              f"p={result.pvalue:.4f}  "
              f"{'✓' if result.pvalue < 0.05 else ' '}",
              file=sys.stderr)

    print(f"\nTotal forward passes: {n_pairs_total * 2}, elapsed {time.perf_counter()-t0:.1f}s", file=sys.stderr)

    # Cleanup hooks
    for h in handles:
        h.remove()

    # Aggregate gate
    n_pass = sum(1 for m in per_mech_results.values()
                 if m["mean_diff"] > 0 and m["p_one_sided_gt"] < 0.05)
    n_total_mech = len(per_mech_results)
    print(f"\nGate: {n_pass}/{n_total_mech} mechanisms with mean_diff > 0 and p < 0.05",
          file=sys.stderr)
    print(f"      → {'PASS' if n_pass >= 4 else 'FAIL'} (target: ≥4/5)", file=sys.stderr)

    payload = {
        "metadata": {
            "target_model": target_model,
            "basis": str(args.basis),
            "pairs": str(args.pairs),
            "n_pairs_total": n_pairs_total,
            "n_forward_passes": n_pairs_total * 2,
        },
        "per_mechanism": per_mech_results,
        "summary": {
            "n_pass_p_lt_005": n_pass,
            "n_total_mechanisms": n_total_mech,
            "gate_pass": bool(n_pass >= 4),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(f"\nwrote {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
