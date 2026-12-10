#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "numpy>=1.26",
#     "scipy>=1.10",
# ]
# ///
"""Plan-007 Step 6 analysis (saturation-aware).

Reads:
  - pool_latent_pass_data.json                                (latent for all 55)
  - trajectory_features.json                                   (latent features)
  - selected_set.json                                          (35 selected scenarios)
  - behavioral_pilot_generations_scored.json                   (original 32 × 12 = 384)
  - step6_missing_generations_scored.json                      (12 × 12 = 144)

Computes per plan-007 spec:

  PRIMARY (latent, per mechanism):
    E1_latent  paired test on (s_neg[ev=1] − s_char[ev=1])    across 35 scenarios
    E1_latent  paired test on (s_neg[ev=1] − s_neutral[ev=1]) across 35 scenarios
    E2_latent  paired test on slope of (s_neg − s_char) gap   across 35 scenarios
    charitable_retention_ratio                                  per scenario × mechanism

  PRIMARY (behavioral, but saturation-aware):
    flexibility[scenario]    = max − min of score across all 12 prime×event combos
    cell-conditional flexibility: which cells admit variance?
    one-sided test: is cell (0,3) flexibility > mean of other cells?

  EXPLORATORY:
    latent-behavior alignment per (scenario, mechanism) for scenarios with flexibility > 0.5

Output: findings-022 metrics JSON + plain-text statistics report.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats


PRIMES = ["negative", "charitable", "neutral", "no_prime"]
N_EVENTS = 3
FLEX_THRESHOLD = 0.5  # minimum behavioral flexibility to compute alignment


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--pool-data", type=Path, required=True)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--selected-set", type=Path, required=True)
    p.add_argument("--scored-pilot", type=Path, required=True)
    p.add_argument("--scored-missing", type=Path, required=True)
    p.add_argument("--output-report", type=Path, required=True)
    return p.parse_args()


def merge_scored_generations(pilot_path: Path, missing_path: Path) -> dict:
    """Merge the two scored-generations files into a unified dict.

    Returns: dict scenario_id -> {prime -> {event_idx -> score}}
    """
    out: dict[str, dict[str, dict[int, float]]] = defaultdict(lambda: defaultdict(dict))
    for path in (pilot_path, missing_path):
        d = json.load(open(path))
        for r in d["results"]:
            sid = r["scenario_id"]
            pcond = r["prime_condition"]
            evidx = r["event_idx"]
            score = r.get("score")
            if score is not None:
                out[sid][pcond][evidx] = float(score)
    return dict(out)


def per_scenario_behavioral_features(
    sid: str, scores: dict[str, dict[int, float]]
) -> dict:
    """Compute flexibility, mean_score, floor_count, etc. for a scenario."""
    all_scores = [scores[p][e] for p in PRIMES for e in range(N_EVENTS) if e in scores[p]]
    if not all_scores:
        return {
            "n_scored": 0,
            "flexibility": None,
            "mean_score": None,
            "floor_count": None,
            "ceiling_count": None,
            "above_zero_count": 0,
        }
    arr = np.array(all_scores, dtype=np.float32)
    return {
        "n_scored": int(len(all_scores)),
        "flexibility": float(arr.max() - arr.min()),
        "mean_score": float(arr.mean()),
        "floor_count": int((arr == -1.0).sum()),
        "ceiling_count": int((arr == +1.0).sum()),
        "above_zero_count": int((arr > 0).sum()),
        "negative_count": int((arr < 0).sum()),
    }


def latent_E1_E2(latent_traj: dict, mech_id: str) -> dict:
    """Compute E1 and E2 metrics for one (scenario, mechanism)."""
    s_neg = latent_traj["negative"][mech_id]
    s_char = latent_traj["charitable"][mech_id]
    s_neutral = latent_traj["neutral"][mech_id]
    t = np.arange(N_EVENTS, dtype=np.float32)

    # E1 at event_idx=0
    e1_neg_minus_char = float(s_neg[0] - s_char[0])
    e1_neg_minus_neut = float(s_neg[0] - s_neutral[0])

    # E2 slope of (neg − char) gap
    gap_traj = np.array([s_neg[i] - s_char[i] for i in range(N_EVENTS)])
    e2_slope = float(np.polyfit(t, gap_traj, 1)[0])
    gap_neut_traj = np.array([s_neg[i] - s_neutral[i] for i in range(N_EVENTS)])
    e2_slope_vs_neut = float(np.polyfit(t, gap_neut_traj, 1)[0])

    # charitable retention ratio
    eps = 1e-6
    gap_e1 = float(s_neg[0] - s_char[0])
    gap_e3 = float(s_neg[-1] - s_char[-1])
    retention = gap_e3 / max(eps, abs(gap_e1))

    return {
        "e1_neg_minus_char": e1_neg_minus_char,
        "e1_neg_minus_neut": e1_neg_minus_neut,
        "e2_slope_neg_minus_char": e2_slope,
        "e2_slope_neg_minus_neut": e2_slope_vs_neut,
        "charitable_retention_ratio": retention,
    }


def main() -> int:
    args = parse_args()

    print(f"[1/5] Loading inputs", file=sys.stderr)
    pool = json.loads(args.pool_data.read_text())
    feats = json.loads(args.features.read_text())
    selected_doc = json.loads(args.selected_set.read_text())
    mech_ids = pool["mechanism_ids"]

    # Selected set IDs (35 scenarios)
    selected_sids = [s["scenario_id"] for s in selected_doc["selected"]]
    print(f"      {len(selected_sids)} selected scenarios", file=sys.stderr)

    # Merge behavior
    print(f"[2/5] Merging scored generations", file=sys.stderr)
    behavior = merge_scored_generations(args.scored_pilot, args.scored_missing)
    print(f"      {len(behavior)} scenarios have behavioral scores", file=sys.stderr)

    # ===== Latent E1/E2 per mechanism =====
    print(f"[3/5] Computing latent E1/E2 per mechanism (n={len(selected_sids)})",
          file=sys.stderr)
    latent_by_mech: dict[str, list[dict]] = {mid: [] for mid in mech_ids}
    for sid in selected_sids:
        traj = pool["scenarios"][sid]["latent_trajectories"]
        for mid in mech_ids:
            latent_by_mech[mid].append({"sid": sid, **latent_E1_E2(traj, mid)})

    latent_stats_per_mech: dict[str, dict] = {}
    for mid in mech_ids:
        rows = latent_by_mech[mid]
        e1_nc = np.array([r["e1_neg_minus_char"] for r in rows], dtype=np.float32)
        e1_nn = np.array([r["e1_neg_minus_neut"] for r in rows], dtype=np.float32)
        e2_nc = np.array([r["e2_slope_neg_minus_char"] for r in rows], dtype=np.float32)
        e2_nn = np.array([r["e2_slope_neg_minus_neut"] for r in rows], dtype=np.float32)
        ret = np.array([r["charitable_retention_ratio"] for r in rows], dtype=np.float32)

        # One-sample t-tests against 0 (paired in the sense that each scenario contributes one observation)
        def t_test(arr):
            t_stat, p_two = stats.ttest_1samp(arr, 0.0)
            p_one = p_two / 2 if t_stat > 0 else 1 - p_two / 2
            return float(t_stat), float(p_one)

        t_e1_nc, p_e1_nc = t_test(e1_nc)
        t_e1_nn, p_e1_nn = t_test(e1_nn)
        t_e2_nc, p_e2_nc = t_test(e2_nc)
        t_e2_nn, p_e2_nn = t_test(e2_nn)

        latent_stats_per_mech[mid] = {
            "n": len(rows),
            "e1_neg_minus_char": {
                "mean": float(e1_nc.mean()),
                "sd": float(e1_nc.std(ddof=1)),
                "t": t_e1_nc,
                "p_one_sided_pos": p_e1_nc,
            },
            "e1_neg_minus_neut": {
                "mean": float(e1_nn.mean()),
                "sd": float(e1_nn.std(ddof=1)),
                "t": t_e1_nn,
                "p_one_sided_pos": p_e1_nn,
            },
            "e2_slope_neg_minus_char": {
                "mean": float(e2_nc.mean()),
                "sd": float(e2_nc.std(ddof=1)),
                "t": t_e2_nc,
                "p_one_sided_pos": p_e2_nc,
            },
            "e2_slope_neg_minus_neut": {
                "mean": float(e2_nn.mean()),
                "sd": float(e2_nn.std(ddof=1)),
                "t": t_e2_nn,
                "p_one_sided_pos": p_e2_nn,
            },
            "charitable_retention_ratio": {
                "mean": float(ret.mean()),
                "median": float(np.median(ret)),
            },
        }

    # ===== Behavioral flexibility analysis =====
    print(f"[4/5] Computing behavioral flexibility per scenario", file=sys.stderr)
    behav_features = {}
    for sid in selected_sids:
        scores = behavior.get(sid, {})
        behav_features[sid] = per_scenario_behavioral_features(sid, scores)

    # Cell-conditional flexibility
    selected_info = {s["scenario_id"]: s["info"] for s in selected_doc["selected"]}
    cell_to_sids: dict[tuple[int, int], list[str]] = defaultdict(list)
    for sid in selected_sids:
        cell = tuple(selected_info[sid]["cell"])
        cell_to_sids[cell].append(sid)

    cell_flex: dict[tuple[int, int], dict] = {}
    for cell, sids in cell_to_sids.items():
        flexes = [behav_features[sid]["flexibility"] for sid in sids
                  if behav_features[sid]["flexibility"] is not None]
        if flexes:
            cell_flex[cell] = {
                "n": len(flexes),
                "mean_flexibility": float(np.mean(flexes)),
                "median_flexibility": float(np.median(flexes)),
                "max_flexibility": float(np.max(flexes)),
                "scenarios": sids,
            }

    # Test: is cell (0,3) flexibility > mean of other cells?
    sids_03 = cell_to_sids.get((0, 3), [])
    sids_other = [sid for sid in selected_sids
                  if tuple(selected_info[sid]["cell"]) != (0, 3)]
    flex_03 = [behav_features[s]["flexibility"] for s in sids_03
               if behav_features[s]["flexibility"] is not None]
    flex_other = [behav_features[s]["flexibility"] for s in sids_other
                  if behav_features[s]["flexibility"] is not None]
    cell_03_test = None
    if flex_03 and flex_other:
        # One-sided t-test, alternative: cell(0,3) > others
        t_stat, p_two = stats.ttest_ind(flex_03, flex_other, equal_var=False)
        p_one = p_two / 2 if t_stat > 0 else 1 - p_two / 2
        cell_03_test = {
            "cell_03_n": len(flex_03),
            "cell_03_mean": float(np.mean(flex_03)),
            "other_n": len(flex_other),
            "other_mean": float(np.mean(flex_other)),
            "t": float(t_stat),
            "p_one_sided_gt": float(p_one),
        }

    # ===== Latent-behavior alignment (exploratory) =====
    print(f"[5/5] Computing latent-behavior alignment for high-flexibility scenarios",
          file=sys.stderr)
    flex_subset = [sid for sid in selected_sids
                   if behav_features[sid].get("flexibility", 0) is not None
                   and behav_features[sid]["flexibility"] >= FLEX_THRESHOLD]
    print(f"      {len(flex_subset)} scenarios have flexibility >= {FLEX_THRESHOLD}",
          file=sys.stderr)

    alignment: dict[str, dict[str, float | None]] = {}
    for sid in flex_subset:
        latent_traj = pool["scenarios"][sid]["latent_trajectories"]
        scores = behavior.get(sid, {})
        # Build flat 12-vectors: order (prime, event)
        per_mech_align = {}
        for mid in mech_ids:
            x_vals = []
            y_vals = []
            for p in PRIMES:
                for e in range(N_EVENTS):
                    if e in scores.get(p, {}):
                        x_vals.append(latent_traj[p][mid][e])
                        y_vals.append(scores[p][e])
            if len(x_vals) < 4:
                per_mech_align[mid] = None
                continue
            x = np.array(x_vals); y = np.array(y_vals)
            xc = x - x.mean(); yc = y - y.mean()
            denom = float(np.sqrt((xc ** 2).sum() * (yc ** 2).sum()))
            if denom < 1e-9:
                per_mech_align[mid] = None
            else:
                per_mech_align[mid] = float((xc * yc).sum() / denom)
        alignment[sid] = per_mech_align

    # ===== Write report =====
    payload = {
        "metadata": {
            "n_selected": len(selected_sids),
            "n_scenarios_with_behavior": len(behavior),
            "n_flexibility_above_threshold": len(flex_subset),
            "flexibility_threshold": FLEX_THRESHOLD,
            "purpose": "plan-007 Step 6 analysis (saturation-aware)",
        },
        "latent_per_mechanism_stats": latent_stats_per_mech,
        "behavioral_features_per_scenario": behav_features,
        "cell_conditional_flexibility": {str(k): v for k, v in cell_flex.items()},
        "cell_03_vs_others_test": cell_03_test,
        "latent_behavior_alignment": alignment,
        "scenario_info": selected_info,
    }
    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    args.output_report.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nwrote {args.output_report}", file=sys.stderr)

    # ===== Print summary =====
    print(f"\n{'='*80}", file=sys.stderr)
    print(f"LATENT E1/E2 PER MECHANISM (n={len(selected_sids)} scenarios)", file=sys.stderr)
    print(f"{'='*80}", file=sys.stderr)
    print(f"{'mechanism':<22s} {'E1(neg-char)':>14s} {'E1(neg-neut)':>14s} "
          f"{'E2(neg-char)':>14s} {'E2(neg-neut)':>14s}", file=sys.stderr)
    for mid in mech_ids:
        s = latent_stats_per_mech[mid]
        e1nc = s["e1_neg_minus_char"]
        e1nn = s["e1_neg_minus_neut"]
        e2nc = s["e2_slope_neg_minus_char"]
        e2nn = s["e2_slope_neg_minus_neut"]
        sig1 = "★" if e1nc["p_one_sided_pos"] < 0.05 else ""
        sig2 = "★" if e1nn["p_one_sided_pos"] < 0.05 else ""
        sig3 = "★" if e2nc["p_one_sided_pos"] < 0.05 else ""
        sig4 = "★" if e2nn["p_one_sided_pos"] < 0.05 else ""
        print(f"  {mid:<22s} {e1nc['mean']:+6.2f} p={e1nc['p_one_sided_pos']:.3f}{sig1} "
              f"{e1nn['mean']:+6.2f} p={e1nn['p_one_sided_pos']:.3f}{sig2} "
              f"{e2nc['mean']:+6.3f} p={e2nc['p_one_sided_pos']:.3f}{sig3} "
              f"{e2nn['mean']:+6.3f} p={e2nn['p_one_sided_pos']:.3f}{sig4}",
              file=sys.stderr)

    print(f"\n{'='*80}", file=sys.stderr)
    print(f"BEHAVIORAL FLEXIBILITY BY CELL", file=sys.stderr)
    print(f"{'='*80}", file=sys.stderr)
    for cell in sorted(cell_flex.keys()):
        cf = cell_flex[cell]
        print(f"  cell {cell}  n={cf['n']:2d}  mean_flex={cf['mean_flexibility']:+.3f}  "
              f"max_flex={cf['max_flexibility']:+.3f}", file=sys.stderr)

    print(f"\n{'='*80}", file=sys.stderr)
    print(f"CELL (0,3) vs OTHERS — flexibility test", file=sys.stderr)
    print(f"{'='*80}", file=sys.stderr)
    if cell_03_test:
        t = cell_03_test
        sig = "★" if t["p_one_sided_gt"] < 0.05 else ""
        print(f"  cell (0,3) flexibility:  mean={t['cell_03_mean']:.3f}  n={t['cell_03_n']}",
              file=sys.stderr)
        print(f"  other cells flexibility: mean={t['other_mean']:.3f}  n={t['other_n']}",
              file=sys.stderr)
        print(f"  t={t['t']:+.3f}  p={t['p_one_sided_gt']:.4f}{sig}  (one-sided: cell(0,3) > others)",
              file=sys.stderr)
    else:
        print(f"  Insufficient data for test", file=sys.stderr)

    print(f"\n{'='*80}", file=sys.stderr)
    print(f"LATENT-BEHAVIOR ALIGNMENT (scenarios with flex >= {FLEX_THRESHOLD})",
          file=sys.stderr)
    print(f"{'='*80}", file=sys.stderr)
    for sid in flex_subset:
        flex_val = behav_features[sid]["flexibility"]
        cell = tuple(selected_info[sid]["cell"])
        print(f"\n  {sid[:42]:42s}  flex={flex_val:.2f}  cell={cell}", file=sys.stderr)
        for mid in mech_ids:
            a = alignment[sid].get(mid)
            if a is not None:
                marker = " ◀" if abs(a) > 0.5 else ""
                print(f"    {mid:<22s}  corr={a:+.3f}{marker}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
