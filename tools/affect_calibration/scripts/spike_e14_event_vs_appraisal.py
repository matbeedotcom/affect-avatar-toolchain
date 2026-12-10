#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "torch>=2.4",
#     "transformers>=4.46",
#     "huggingface_hub>=0.23",
#     "numpy>=1.26",
#     "scipy>=1.13",
#     "matplotlib>=3.8",
# ]
# ///
"""Event-vs-appraisal dissociation (QA-001 round-2 Q2, strategic-priority #2).

For each event, pair charitable vs unjust appraisals (event sentence identical;
appraisal content differs). Forward both texts (event + appraisal) through
Qwen3.5-9B at L24, mean-pool, project onto B[appraisal_unjust]:

    full_charitable = event + " " + charitable
    full_unjust     = event + " " + unjust

    s_charitable = h_charitable · B[appraisal_unjust]
    s_unjust     = h_unjust     · B[appraisal_unjust]
    diff         = s_unjust − s_charitable

Aggregate across N events with paired one-sided t-test.

Acceptance: mean(diff) > 0 with p < 0.05 → appraisal_unjust direction tracks
appraisal content over event identity (appraisal-centric, not event-centric).

Outputs:
    artifacts/mechanism_basis/event_vs_appraisal_results.json
    artifacts/mechanism_basis/demos/event_vs_appraisal/figure.png  (optional)

Usage:
    uv run scripts/spike_e14_event_vs_appraisal.py \\
        --basis artifacts/mechanism_basis/qwen3.5-9b-post_layer24_mechanism_basis.npz \\
        --pairs data/mechanisms/event_vs_appraisal_pairs.json \\
        --output artifacts/mechanism_basis/event_vs_appraisal_results.json \\
        --figure-output artifacts/mechanism_basis/demos/event_vs_appraisal/figure.png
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
    p.add_argument("--mechanism", type=str, default="appraisal_unjust",
                   help="Which mechanism direction to test against")
    p.add_argument("--model", type=str, default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="bfloat16")
    p.add_argument("--max-tokens-per-text", type=int, default=128)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--figure-output", type=Path, default=None)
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

    if args.mechanism not in mech_ids:
        print(f"error: mechanism {args.mechanism} not in basis ({mech_ids})", file=sys.stderr)
        return 2

    mech_idx = mech_ids.index(args.mechanism)
    layer = layer_per_mech[args.mechanism]
    print(f"      testing {args.mechanism} at layer {layer}", file=sys.stderr)

    print(f"[2/4] Loading pairs from {args.pairs}", file=sys.stderr)
    pairs_doc = json.loads(args.pairs.read_text())
    events = pairs_doc["events"]
    print(f"      {len(events)} events ({len(events) * 2} forward passes)", file=sys.stderr)

    print(f"[3/4] Loading {target_model} ({args.dtype}) on {args.device}", file=sys.stderr)
    tokenizer = AutoTokenizer.from_pretrained(target_model)
    model = (
        AutoModelForCausalLM.from_pretrained(target_model, torch_dtype=DTYPE)
        .to(args.device)
        .eval()
    )

    captured: dict = {}
    def hook(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        captured["h"] = h.detach()
    handle = model.model.layers[layer].register_forward_hook(hook)

    def project(text: str) -> float:
        inp = tokenizer(text, return_tensors="pt", truncation=True, max_length=args.max_tokens_per_text).to(args.device)
        with torch.no_grad():
            model(**inp)
        h = captured["h"][0].float().mean(dim=0).cpu().numpy()
        return float(h @ B[mech_idx])

    print(f"[4/4] Projecting and computing diffs", file=sys.stderr)
    t0 = time.perf_counter()
    per_event = []
    diffs = []
    for ev in events:
        full_charitable = ev["event"] + " " + ev["charitable"]
        full_unjust     = ev["event"] + " " + ev["unjust"]
        s_c = project(full_charitable)
        s_u = project(full_unjust)
        d = s_u - s_c
        diffs.append(d)
        per_event.append({
            "event_id": ev["event_id"],
            "event": ev["event"],
            "charitable": ev["charitable"],
            "unjust": ev["unjust"],
            "s_charitable": s_c,
            "s_unjust": s_u,
            "diff": d,
        })
        flag = "✓" if d > 0 else "✗"
        print(f"  {ev['event_id']:25s} s_chr={s_c:+7.3f} s_unj={s_u:+7.3f} diff={d:+7.3f} {flag}",
              file=sys.stderr)

    diffs = np.array(diffs)
    result = stats.ttest_1samp(diffs, 0.0, alternative="greater")
    n_pos = int((diffs > 0).sum())

    print(f"\nElapsed: {time.perf_counter()-t0:.1f}s", file=sys.stderr)
    print(f"\nMean(diff) = {diffs.mean():+.3f}", file=sys.stderr)
    print(f"Std(diff)  = {diffs.std(ddof=1):.3f}", file=sys.stderr)
    print(f"t-stat     = {result.statistic:+.2f}", file=sys.stderr)
    print(f"p (one-sided gt) = {result.pvalue:.6f}", file=sys.stderr)
    print(f"Sign       = {n_pos}/{len(diffs)}", file=sys.stderr)
    print(f"Gate       = {'PASS' if (diffs.mean() > 0 and result.pvalue < 0.05) else 'FAIL'} "
          f"(target: mean(diff) > 0 AND p<0.05)", file=sys.stderr)

    handle.remove()
    del model
    import gc; gc.collect()
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()

    payload = {
        "metadata": {
            "target_model": target_model,
            "basis": str(args.basis),
            "pairs": str(args.pairs),
            "mechanism_tested": args.mechanism,
            "layer": layer,
            "n_events": len(events),
        },
        "per_event": per_event,
        "summary": {
            "n_events": len(events),
            "mean_diff": float(diffs.mean()),
            "std_diff": float(diffs.std(ddof=1)),
            "t_stat": float(result.statistic),
            "p_one_sided_gt": float(result.pvalue),
            "n_positive_diffs": n_pos,
            "gate_pass": bool(diffs.mean() > 0 and result.pvalue < 0.05),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(f"\nwrote {args.output}", file=sys.stderr)

    # Optional figure
    if args.figure_output:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13, 5))

        # Left: per-event paired bars
        x = np.arange(len(events))
        labels = [ev["event_id"] for ev in events]
        s_c_arr = np.array([pe["s_charitable"] for pe in per_event])
        s_u_arr = np.array([pe["s_unjust"] for pe in per_event])
        ax_l.bar(x - 0.2, s_c_arr, 0.4, color="#2ca02c", label="charitable appraisal")
        ax_l.bar(x + 0.2, s_u_arr, 0.4, color="#d62728", label="unjust appraisal")
        ax_l.axhline(0, color="black", linewidth=0.8)
        ax_l.set_xticks(x)
        ax_l.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax_l.set_ylabel(f"s = h · B[{args.mechanism}]")
        ax_l.set_title("Per-event paired projection on appraisal_unjust direction")
        ax_l.legend(loc="best", fontsize=8)
        ax_l.grid(axis="y", alpha=0.3)

        # Right: paired diff bars + mean line
        ax_r.bar(x, diffs, 0.6, color=["#2ca02c" if d > 0 else "#d62728" for d in diffs])
        ax_r.axhline(0, color="black", linewidth=0.8)
        ax_r.axhline(diffs.mean(), color="purple", linewidth=2, linestyle="--",
                     label=f"mean = {diffs.mean():+.2f}")
        ax_r.set_xticks(x)
        ax_r.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax_r.set_ylabel("s(unjust) − s(charitable)")
        ax_r.set_title(f"Paired diff per event (n={len(events)}, p={result.pvalue:.4f}, sign={n_pos}/{len(events)})")
        ax_r.legend(loc="best", fontsize=8)
        ax_r.grid(axis="y", alpha=0.3)

        fig.suptitle("Event-vs-appraisal dissociation: same event, different appraisal\n"
                     "Probe tracks appraisal content over event identity",
                     fontsize=12, y=1.02)
        fig.tight_layout()
        args.figure_output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.figure_output, dpi=140, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {args.figure_output}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
