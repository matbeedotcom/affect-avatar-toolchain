#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "numpy>=1.26",
# ]
# ///
"""Plan-006 Step 3 — trajectory feature extraction.

Reads pool_latent_pass_data.json (Step 2 output). For each scenario, computes:

  Per (prime × mechanism) within-prime features:
    s_event1, s_event2, s_event3 (raw)
    slope        (linear regression of s vs event_idx)
    curvature    (quadratic coefficient)
    auc          (trapezoid integral over event indices)
    peak_event   (argmax)
    range        (max − min)

  Per mechanism cross-prime features:
    neg_minus_char_at_e1
    neg_minus_neutral_at_e1
    neg_minus_char_slope             (slope of (s_neg − s_char) gap across events)
    neg_minus_neutral_slope          (same vs neutral)
    max_inter_prime_divergence       (max gap across all event indices)
    refresh_gain_under_neg_prime     (s_neg_e3 − s_neg_e1)
    refresh_gain_under_no_prime      (s_no_prime_e3 − s_no_prime_e1)

Concatenates into a per-scenario feature_vector for PCA input. Feature names
are stored alongside so dimensions are interpretable downstream.

Usage:
    uv run --script scripts/spike_e19_trajectory_features.py \
        --pool-data artifacts/mechanism_basis/candidate_pool/pool_latent_pass_data.json \
        --features-output artifacts/mechanism_basis/candidate_pool/trajectory_features.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


PRIMES = ["negative", "charitable", "neutral", "no_prime"]
N_EVENTS = 3


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--pool-data", type=Path, required=True)
    p.add_argument("--features-output", type=Path, required=True)
    return p.parse_args()


def within_prime_features(traj: list[float]) -> dict[str, float]:
    """Compute trajectory features from a 3-point trajectory."""
    arr = np.array(traj, dtype=np.float32)
    t = np.arange(len(arr), dtype=np.float32)

    # Linear regression slope
    slope = float(np.polyfit(t, arr, 1)[0])

    # Quadratic coefficient (curvature)
    curvature = float(np.polyfit(t, arr, 2)[0])

    # Trapezoidal AUC
    auc = float(np.trapezoid(arr, t)) if hasattr(np, "trapezoid") else float(np.trapz(arr, t))

    # Peak event idx and range
    peak_event = int(np.argmax(arr))
    range_val = float(arr.max() - arr.min())

    return {
        "s_event1": float(arr[0]),
        "s_event2": float(arr[1]),
        "s_event3": float(arr[2]),
        "slope": slope,
        "curvature": curvature,
        "auc": auc,
        "peak_event": peak_event,
        "range": range_val,
    }


def cross_prime_features(latent_trajectories: dict, mech_id: str) -> dict[str, float]:
    """Compute cross-prime features for one mechanism."""
    s_neg = latent_trajectories["negative"][mech_id]
    s_char = latent_trajectories["charitable"][mech_id]
    s_neut = latent_trajectories["neutral"][mech_id]
    s_no = latent_trajectories["no_prime"][mech_id]

    t = np.arange(N_EVENTS, dtype=np.float32)

    # E1 gaps (carry-through bias)
    neg_minus_char_at_e1 = float(s_neg[0] - s_char[0])
    neg_minus_neutral_at_e1 = float(s_neg[0] - s_neut[0])

    # Slope of gaps across events (compounding metric)
    gap_neg_char = np.array([s_neg[i] - s_char[i] for i in range(N_EVENTS)])
    gap_neg_neut = np.array([s_neg[i] - s_neut[i] for i in range(N_EVENTS)])
    neg_minus_char_slope = float(np.polyfit(t, gap_neg_char, 1)[0])
    neg_minus_neutral_slope = float(np.polyfit(t, gap_neg_neut, 1)[0])

    # Max divergence across all (prime_pair, event) combinations
    all_pairs = [
        (s_neg, s_char), (s_neg, s_neut), (s_neg, s_no),
        (s_char, s_neut), (s_char, s_no), (s_neut, s_no),
    ]
    max_inter_prime_divergence = float(max(
        abs(a[i] - b[i]) for (a, b) in all_pairs for i in range(N_EVENTS)
    ))

    # Refresh gain (s_event3 − s_event1) under each prime: tells us whether
    # ambiguous events refresh / accumulate the mechanism state under that
    # prime's initial conditions
    refresh_gain_neg = float(s_neg[-1] - s_neg[0])
    refresh_gain_char = float(s_char[-1] - s_char[0])
    refresh_gain_neut = float(s_neut[-1] - s_neut[0])
    refresh_gain_no = float(s_no[-1] - s_no[0])

    # Charitable-prime retention dynamics (per the user's framing in plan-006).
    # Question: does the charitable prime hold its position relative to negative
    # across events, or does it erode toward negative as events accumulate?
    #
    # Definitions:
    #   gap_at_e1 = s_negative[e1] - s_charitable[e1]   initial separation
    #   gap_at_e3 = s_negative[e3] - s_charitable[e3]   final separation
    #
    #   retention_ratio = gap_at_e3 / max(eps, abs(gap_at_e1))
    #     ≈ 1.0 → charitable maintains its position (full retention)
    #     > 1.0 → charitable separates further from negative (framing reinforced)
    #     < 1.0 → charitable converges toward negative (framing eroding)
    #     ≈ 0.0 → complete erosion (charitable indistinguishable from negative)
    #     < 0.0 → charitable crossed past negative
    #
    #   erosion_raw = gap_at_e1 - gap_at_e3   (positive = erosion)
    eps = 1e-6
    gap_e1 = float(s_neg[0] - s_char[0])
    gap_e3 = float(s_neg[-1] - s_char[-1])
    charitable_retention_ratio = gap_e3 / max(eps, abs(gap_e1))
    charitable_erosion_raw = gap_e1 - gap_e3

    return {
        "neg_minus_char_at_e1": neg_minus_char_at_e1,
        "neg_minus_neutral_at_e1": neg_minus_neutral_at_e1,
        "neg_minus_char_slope": neg_minus_char_slope,
        "neg_minus_neutral_slope": neg_minus_neutral_slope,
        "max_inter_prime_divergence": max_inter_prime_divergence,
        "refresh_gain_under_neg_prime": refresh_gain_neg,
        "refresh_gain_under_char_prime": refresh_gain_char,
        "refresh_gain_under_neutral_prime": refresh_gain_neut,
        "refresh_gain_under_no_prime": refresh_gain_no,
        "charitable_retention_ratio": charitable_retention_ratio,
        "charitable_erosion_raw": charitable_erosion_raw,
    }


def flatten_features(
    trajectory_features: dict,
    cross_prime: dict,
    mech_ids: list[str],
) -> tuple[list[float], list[str]]:
    """Concatenate all features into a single flat vector with names.

    Order: per-prime per-mechanism (within-prime features), then per-mechanism
    cross-prime features. Names are deterministic and reproducible.
    """
    vec = []
    names = []
    feat_keys = ["s_event1", "s_event2", "s_event3", "slope", "curvature", "auc", "peak_event", "range"]
    for prime in PRIMES:
        for mid in mech_ids:
            for fk in feat_keys:
                vec.append(trajectory_features[prime][mid][fk])
                names.append(f"{prime}/{mid}/{fk}")

    cross_keys = list(next(iter(cross_prime.values())).keys())
    for mid in mech_ids:
        for ck in cross_keys:
            vec.append(cross_prime[mid][ck])
            names.append(f"cross/{mid}/{ck}")

    return vec, names


def main() -> int:
    args = parse_args()

    print(f"[1/3] Loading pool data from {args.pool_data}", file=sys.stderr)
    pool = json.loads(args.pool_data.read_text())
    mech_ids = pool["mechanism_ids"]
    n_scen = len(pool["scenarios"])
    print(f"      {n_scen} scenarios × {len(PRIMES)} primes × {len(mech_ids)} mechanisms",
          file=sys.stderr)

    print(f"[2/3] Computing per-scenario features", file=sys.stderr)

    out = {
        "metadata": {
            "source_pool_data": str(args.pool_data),
            "n_scenarios": n_scen,
            "n_features_per_scenario": None,  # filled after first scenario
            "primes": PRIMES,
            "mechanism_ids": mech_ids,
            "purpose": "plan-006 Step 3 — trajectory feature extraction",
        },
        "scenarios": {},
        "feature_names": None,
    }

    for sid, sc_data in pool["scenarios"].items():
        latent_trajectories = sc_data["latent_trajectories"]

        # Within-prime features per (prime × mechanism)
        traj_features: dict[str, dict[str, dict[str, float]]] = {}
        for prime in PRIMES:
            traj_features[prime] = {}
            for mid in mech_ids:
                traj = latent_trajectories[prime][mid]
                traj_features[prime][mid] = within_prime_features(traj)

        # Cross-prime features per mechanism
        cross_prime: dict[str, dict[str, float]] = {}
        for mid in mech_ids:
            cross_prime[mid] = cross_prime_features(latent_trajectories, mid)

        # Flatten into single feature vector
        feat_vec, feat_names = flatten_features(traj_features, cross_prime, mech_ids)

        out["scenarios"][sid] = {
            "scenario_id": sid,
            "domain": sc_data.get("domain"),
            "protagonist": sc_data.get("protagonist"),
            "trajectory_features": traj_features,
            "cross_prime_features": cross_prime,
            "feature_vector": feat_vec,
        }

        if out["feature_names"] is None:
            out["feature_names"] = feat_names
            out["metadata"]["n_features_per_scenario"] = len(feat_vec)

    print(f"[3/3] Writing features to {args.features_output}", file=sys.stderr)
    args.features_output.parent.mkdir(parents=True, exist_ok=True)
    args.features_output.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {args.features_output}", file=sys.stderr)
    print(f"\n  feature_vector dim per scenario: {len(out['feature_names'])}", file=sys.stderr)
    print(f"  total feature rows: {n_scen}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
