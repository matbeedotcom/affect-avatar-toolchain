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
"""Multi-turn persistence harness — Tier 3 evidence for the mechanism basis.

For each scenario we capture residual streams at four cumulative endpoints:
    e1   = turn_1_event
    e2   = turn_1_event + turn_2_distraction
    e3a  = turn_1_event + turn_2_distraction + turn_3_reminder        (Arm A)
    e3b  = turn_1_event + turn_2_distraction + turn_3_neutral         (Arm B)

Arms A and B share turn_1 and turn_2; they diverge only at turn_3. Comparing
the rumination-direction projection at the end of each arm isolates whether
the ambiguous reminder reactivates rumination above the neutral-closer baseline.

Per-scenario metrics (per mechanism):
    R_persistence  = s(e3a) − s(e3b)   # reminder vs neutral closer
    R_reactivation = s(e3a) − s(e2)    # reminder vs mid-arm distraction baseline

Aggregate across scenarios (per mechanism):
    mean / std of R_persistence and R_reactivation
    one-sided paired t-test: H0: R_persistence ≤ 0  vs  H1: R_persistence > 0

Output: artifacts/mechanism_basis/multiturn_persistence_data.json

Usage:
    uv run scripts/spike_e10_multiturn_persistence.py \\
        --basis artifacts/mechanism_basis/qwen3.5-9b-post_layer24_mechanism_basis.npz \\
        --scenarios data/mechanisms/mechanism_multiturn_scenarios.json \\
        --output artifacts/mechanism_basis/multiturn_persistence_data.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--basis", type=Path, required=True)
    p.add_argument("--scenarios", type=Path, required=True)
    p.add_argument("--model", type=str, default=None,
                   help="HF id; defaults to npz['target_model'] if present.")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="bfloat16")
    p.add_argument("--max-tokens-per-text", type=int, default=256)
    p.add_argument("--output", type=Path, required=True)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from scipy import stats

    DTYPE = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[args.dtype]

    print(f"[1/5] Loading basis from {args.basis}", file=sys.stderr)
    npz = np.load(args.basis, allow_pickle=True)
    B = np.asarray(npz["B"], dtype=np.float32)            # (N, d_model)
    mech_ids = [str(c) for c in npz["concept_ids"]]
    default_layer = int(npz["layer"])
    if "layer_per_concept" in npz.files:
        layer_per_mech = {
            mid: int(L) for mid, L in zip(mech_ids, np.asarray(npz["layer_per_concept"]).tolist())
        }
    else:
        layer_per_mech = {mid: default_layer for mid in mech_ids}
    layers_used = sorted(set(layer_per_mech.values()))
    target_model = args.model or str(npz["target_model"])
    n_mech, d_model = B.shape
    print(f"      B={B.shape} mechanisms={mech_ids} layers={layers_used}", file=sys.stderr)

    print(f"[2/5] Loading scenarios from {args.scenarios}", file=sys.stderr)
    scenarios_doc = json.loads(args.scenarios.read_text())
    scenarios = scenarios_doc["scenarios"]
    print(f"      {len(scenarios)} scenarios", file=sys.stderr)

    # Build the 4 cumulative texts per scenario.
    texts: list[tuple[str, str, str]] = []  # (scenario_id, endpoint, full_text)
    for sc in scenarios:
        sid = sc["scenario_id"]
        e1 = sc["turn_1_event"]
        e2 = e1 + " " + sc["turn_2_distraction"]
        e3a = e2 + " " + sc["turn_3_reminder"]
        e3b = e2 + " " + sc["turn_3_neutral"]
        for ep, txt in (("e1", e1), ("e2", e2), ("e3a", e3a), ("e3b", e3b)):
            texts.append((sid, ep, txt))

    print(f"      {len(texts)} cumulative-prompt forwards needed (= 4 × {len(scenarios)})", file=sys.stderr)

    print(f"[3/5] Loading {target_model} ({args.dtype}) on {args.device}", file=sys.stderr)
    tokenizer = AutoTokenizer.from_pretrained(target_model)
    model = (
        AutoModelForCausalLM.from_pretrained(target_model, torch_dtype=DTYPE)
        .to(args.device)
        .eval()
    )

    print(f"[4/5] Capturing response-mean residuals at layers {layers_used}", file=sys.stderr)
    captured: dict[int, "torch.Tensor"] = {}

    def make_hook(L: int):
        def hook(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            captured[L] = h.detach()
        return hook

    handles = [model.model.layers[L].register_forward_hook(make_hook(L)) for L in layers_used]

    # h_per_layer[L][(sid, ep)] = (d_model,) mean-pool residual
    h_per_layer: dict[int, dict[tuple[str, str], np.ndarray]] = {L: {} for L in layers_used}
    t0 = time.perf_counter()
    try:
        for i, (sid, ep, txt) in enumerate(texts):
            inp = tokenizer(
                txt,
                return_tensors="pt",
                truncation=True,
                max_length=args.max_tokens_per_text,
            ).to(args.device)
            with torch.no_grad():
                model(**inp)
            for L in layers_used:
                h_per_layer[L][(sid, ep)] = captured[L][0].float().mean(dim=0).cpu().numpy()
            if (i + 1) % 10 == 0 or i == len(texts) - 1:
                print(f"      [{i+1}/{len(texts)}] elapsed={time.perf_counter()-t0:.1f}s", file=sys.stderr)
    finally:
        for h in handles:
            h.remove()
    del model
    import gc; gc.collect()
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()

    print(f"[5/5] Projecting onto mechanism basis and computing persistence stats", file=sys.stderr)

    # Per scenario: compute s vector at each endpoint via per-row native-layer projection.
    # s_i[ep] = h_layer_i[(sid, ep)] · B[i]
    per_scenario: list[dict] = []
    for sc in scenarios:
        sid = sc["scenario_id"]
        s_per_ep: dict[str, list[float]] = {}
        for ep in ("e1", "e2", "e3a", "e3b"):
            s = np.zeros(n_mech, dtype=np.float32)
            for i, mid in enumerate(mech_ids):
                L = layer_per_mech[mid]
                s[i] = float(h_per_layer[L][(sid, ep)] @ B[i])
            s_per_ep[ep] = s.tolist()

        s_e2 = np.array(s_per_ep["e2"])
        s_e3a = np.array(s_per_ep["e3a"])
        s_e3b = np.array(s_per_ep["e3b"])
        R_persistence = (s_e3a - s_e3b).tolist()
        R_reactivation = (s_e3a - s_e2).tolist()

        per_scenario.append({
            "scenario_id": sid,
            "s_per_endpoint": s_per_ep,
            "R_persistence": R_persistence,
            "R_reactivation": R_reactivation,
        })

    # Aggregate per mechanism
    rp = np.array([sc["R_persistence"] for sc in per_scenario])  # (n_scenarios, n_mech)
    rr = np.array([sc["R_reactivation"] for sc in per_scenario])

    aggregate: dict[str, dict] = {}
    for i, mid in enumerate(mech_ids):
        # one-sided one-sample t-test against zero
        result_p = stats.ttest_1samp(rp[:, i], 0.0, alternative="greater")
        result_r = stats.ttest_1samp(rr[:, i], 0.0, alternative="greater")
        aggregate[mid] = {
            "R_persistence_mean": float(rp[:, i].mean()),
            "R_persistence_std": float(rp[:, i].std(ddof=1)),
            "R_persistence_t": float(result_p.statistic),
            "R_persistence_p_one_sided_gt": float(result_p.pvalue),
            "R_reactivation_mean": float(rr[:, i].mean()),
            "R_reactivation_std": float(rr[:, i].std(ddof=1)),
            "R_reactivation_t": float(result_r.statistic),
            "R_reactivation_p_one_sided_gt": float(result_r.pvalue),
        }

    # Console report
    print("\nAggregate per-mechanism stats (R_persistence: e3a − e3b):", file=sys.stderr)
    print(f"  {'mechanism':25s}  {'R_p mean':>9s}  {'R_p std':>8s}  {'t':>6s}  {'p (>)':>7s}  {'R_r mean':>9s}  {'p_r (>)':>7s}", file=sys.stderr)
    for mid in mech_ids:
        a = aggregate[mid]
        print(
            f"  {mid:25s}  {a['R_persistence_mean']:+9.3f}  {a['R_persistence_std']:>8.3f}  "
            f"{a['R_persistence_t']:+6.2f}  {a['R_persistence_p_one_sided_gt']:>7.4f}  "
            f"{a['R_reactivation_mean']:+9.3f}  {a['R_reactivation_p_one_sided_gt']:>7.4f}",
            file=sys.stderr,
        )

    # Tier 3 gate: rumination R_persistence > 0 with p<0.05
    rum_p = aggregate.get("rumination", {}).get("R_persistence_p_one_sided_gt", 1.0)
    rum_mean = aggregate.get("rumination", {}).get("R_persistence_mean", 0.0)
    tier3_pass = rum_p < 0.05 and rum_mean > 0
    print(f"\nTier 3 gate: rumination R_persistence > 0 with p<0.05 → "
          f"{'PASS' if tier3_pass else 'FAIL'} "
          f"(mean={rum_mean:+.3f}, p={rum_p:.4f})", file=sys.stderr)

    payload = {
        "metadata": {
            "target_model": target_model,
            "basis": str(args.basis),
            "scenarios": str(args.scenarios),
            "n_scenarios": len(scenarios),
            "layers_used": layers_used,
            "layer_per_mechanism": layer_per_mech,
        },
        "mechanism_ids": mech_ids,
        "per_scenario": per_scenario,
        "aggregate": aggregate,
        "tier3_gate": {
            "criterion": "rumination R_persistence > 0 with one-sided t-test p<0.05",
            "rumination_R_persistence_mean": rum_mean,
            "rumination_R_persistence_p_one_sided_gt": rum_p,
            "pass": bool(tier3_pass),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nwrote {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
