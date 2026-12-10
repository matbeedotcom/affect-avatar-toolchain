#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "numpy>=1.26",
#     "scikit-learn>=1.4",
#     "matplotlib>=3.8",
# ]
# ///
"""Plan-006 Step 5c — Augmented features + composite selection scoring.

Reads:
  - pool_latent_pass_data.json (Step 2)            — latent trajectories for all N=55
  - trajectory_features.json (Step 3)              — 258-dim latent feature row
  - pca_clustering.json (Step 4)                   — current PC1×PC2 grid
  - pilot_subset.json (Step 5a)                    — 32 stratified scenarios
  - behavioral_pilot_generations_scored.json       — generations with manual −1.0/+1.0 scores

Computes:
  - Behavioral features per scenario:
      mean_score_by_prime, score_slope_by_prime, score_range_by_prime,
      mean_score_overall, max_inter_prime_divergence, refusal_count,
      behavioral_saturation_flag (any score at ±1.0 floor/ceiling)
  - Latent-behavior alignment per mechanism per scenario:
      pearson(s_mech[event_idx], behavior_score[event_idx]) across primes×events
  - Augments per-scenario feature vector with these behavioral features
  - Re-PCAs on augmented features

Applies composite selection score per user's rubric:

    selection_value =
        coverage_bonus            (closer to cluster centroid + cell-rarity bonus)
      + mechanism_asymmetry_bonus (range of |slope| across mechanisms)
      + compounding_candidate_bonus (slope magnitude on appraisal_unjust or others)
      + latent_behavior_alignment_bonus (correlation magnitude)
      − saturation_penalty
      − refusal_penalty
      − overrepresented_region_penalty (1/cell_density)

Selects top ~35 scenarios for the Step 6 full experiment. The unselected
scenarios remain in the pool for follow-up / diagnostic analysis.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


PRIMES = ["negative", "charitable", "neutral", "no_prime"]
N_EVENTS = 3


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--pool-data", type=Path, required=True)
    p.add_argument("--features", type=Path, required=True,
                   help="trajectory_features.json (latent features)")
    p.add_argument("--pca", type=Path, required=True,
                   help="pca_clustering.json (current latent PCA)")
    p.add_argument("--pilot-subset", type=Path, required=True)
    p.add_argument("--scored-generations", type=Path, required=True,
                   help="behavioral_pilot_generations_scored.json (scores filled in)")
    p.add_argument("--target-final-n", type=int, default=35)
    p.add_argument("--augmented-features-output", type=Path, required=True)
    p.add_argument("--augmented-pca-output", type=Path, required=True)
    p.add_argument("--selected-set-output", type=Path, required=True)
    return p.parse_args()


def compute_behavioral_features(scored_results: list[dict]) -> dict[str, dict]:
    """Aggregate behavioral features per scenario.

    Returns: dict scenario_id -> features dict
    """
    by_scenario: dict[str, list[dict]] = defaultdict(list)
    for r in scored_results:
        by_scenario[r["scenario_id"]].append(r)

    out: dict[str, dict] = {}
    for sid, rows in by_scenario.items():
        per_prime: dict[str, list[float | None]] = {p: [None] * N_EVENTS for p in PRIMES}
        refusal_count = 0
        for r in rows:
            if r.get("refused"):
                refusal_count += 1
            score = r.get("score")
            if score is None:
                continue
            per_prime[r["prime_condition"]][r["event_idx"]] = float(score)

        # Mean per prime, slope per prime, range per prime
        features: dict = {
            "refusal_count": refusal_count,
            "n_scored": sum(1 for r in rows if r.get("score") is not None),
        }
        prime_slopes = {}
        prime_means = {}
        prime_ranges = {}
        all_scores = []
        for p in PRIMES:
            traj = per_prime[p]
            valid = [s for s in traj if s is not None]
            if len(valid) < 2:
                prime_slopes[p] = None
                prime_means[p] = None
                prime_ranges[p] = None
                continue
            valid_arr = np.array(valid, dtype=np.float32)
            t_arr = np.array([i for i, s in enumerate(traj) if s is not None], dtype=np.float32)
            try:
                slope = float(np.polyfit(t_arr, valid_arr, 1)[0])
            except Exception:
                slope = None
            prime_slopes[p] = slope
            prime_means[p] = float(valid_arr.mean())
            prime_ranges[p] = float(valid_arr.max() - valid_arr.min())
            all_scores.extend(valid)
        features["mean_score_by_prime"] = prime_means
        features["score_slope_by_prime"] = prime_slopes
        features["score_range_by_prime"] = prime_ranges
        features["mean_score_overall"] = float(np.mean(all_scores)) if all_scores else None

        # Max inter-prime divergence (across events)
        max_div = 0.0
        for p1 in PRIMES:
            for p2 in PRIMES:
                if p1 >= p2:
                    continue
                for ev in range(N_EVENTS):
                    s1 = per_prime[p1][ev]
                    s2 = per_prime[p2][ev]
                    if s1 is None or s2 is None:
                        continue
                    div = abs(s1 - s2)
                    if div > max_div:
                        max_div = div
        features["max_inter_prime_divergence_behavior"] = float(max_div)

        # Behavioral saturation: any score at ±1.0
        features["behavioral_saturation_flag"] = any(
            (s is not None and abs(s) >= 0.99) for traj in per_prime.values() for s in traj
        )
        # Per-prime traj for downstream
        features["per_prime_score_traj"] = per_prime

        out[sid] = features
    return out


def compute_latent_behavior_alignment(
    pool: dict, behavioral: dict[str, dict], mech_ids: list[str]
) -> dict[str, dict[str, float | None]]:
    """For each (scenario, mechanism), Pearson correlation between latent s and
    behavior score across all (prime, event) pairs with both available."""
    out: dict[str, dict[str, float | None]] = {}
    for sid, bf in behavioral.items():
        latent = pool["scenarios"][sid]["latent_trajectories"]
        traj_behavior = bf["per_prime_score_traj"]
        out[sid] = {}
        for mid in mech_ids:
            xs: list[float] = []
            ys: list[float] = []
            for p in PRIMES:
                for ev in range(N_EVENTS):
                    s_latent = latent[p][mid][ev]
                    s_behav = traj_behavior[p][ev]
                    if s_behav is None:
                        continue
                    xs.append(s_latent)
                    ys.append(s_behav)
            if len(xs) < 3:
                out[sid][mid] = None
                continue
            x = np.array(xs)
            y = np.array(ys)
            x_c = x - x.mean()
            y_c = y - y.mean()
            denom = float(np.sqrt((x_c ** 2).sum() * (y_c ** 2).sum()))
            if denom < 1e-9:
                out[sid][mid] = None
            else:
                out[sid][mid] = float((x_c * y_c).sum() / denom)
    return out


def flatten_behavioral_features(
    behavioral: dict[str, dict],
    alignment: dict[str, dict[str, float | None]],
    sid: str,
    mech_ids: list[str],
) -> tuple[list[float], list[str]]:
    """Concatenate behavioral features into a flat row for the scenario.

    Missing values are imputed as 0.0 (after centering).
    """
    vec: list[float] = []
    names: list[str] = []
    bf = behavioral.get(sid)

    # mean_score_by_prime, slope_by_prime, range_by_prime
    for p in PRIMES:
        for feat_name in ("mean_score_by_prime", "score_slope_by_prime", "score_range_by_prime"):
            val = (bf.get(feat_name, {}) if bf else {}).get(p)
            vec.append(float(val) if val is not None else 0.0)
            names.append(f"behavior/{p}/{feat_name}")

    # Scalars
    vec.append(float(bf["mean_score_overall"]) if bf and bf.get("mean_score_overall") is not None else 0.0)
    names.append("behavior/mean_score_overall")
    vec.append(float(bf["max_inter_prime_divergence_behavior"]) if bf else 0.0)
    names.append("behavior/max_inter_prime_divergence")
    vec.append(float(bf["refusal_count"]) if bf else 0.0)
    names.append("behavior/refusal_count")
    vec.append(1.0 if (bf and bf["behavioral_saturation_flag"]) else 0.0)
    names.append("behavior/saturation_flag")

    # Latent-behavior alignment per mechanism
    for mid in mech_ids:
        val = alignment.get(sid, {}).get(mid)
        vec.append(float(val) if val is not None else 0.0)
        names.append(f"alignment/{mid}")

    return vec, names


def compute_selection_scores(
    pool: dict,
    pca: dict,
    latent_feats: dict,
    behavioral: dict[str, dict],
    alignment: dict[str, dict[str, float | None]],
    mech_ids: list[str],
) -> dict[str, dict]:
    """Compute composite selection score per scenario per user's rubric.

    Components:
      + coverage_bonus  — proximity to cell centroid + rarity inverse
      + mechanism_asymmetry_bonus — range of |slope| across mechanisms (latent)
      + compounding_candidate_bonus — magnitude of slope on appraisal_unjust under negative-prime
      + latent_behavior_alignment_bonus — max |correlation| across mechanisms
      − saturation_penalty — count of stuck latent trajectories + behavioral saturation
      − refusal_penalty — refusal_count
      − overrepresented_region_penalty — 1/cell_density (smaller for dense cells)
    """
    proj = pca["per_scenario_projections"]
    grid = pca["coverage_grid"]
    counts = np.array(grid["counts"])
    pc1_e = grid["pc1_edges"]
    pc2_e = grid["pc2_edges"]

    out: dict[str, dict] = {}
    for sid, sc_data in pool["scenarios"].items():
        info = proj[sid]
        pc1 = info["projection"][0]
        pc2 = info["projection"][1]
        bin1 = min(int(np.searchsorted(pc1_e[1:], pc1)), 3)
        bin2 = min(int(np.searchsorted(pc2_e[1:], pc2)), 3)
        cell_density = int(counts[bin1, bin2])

        # Cell centroid in PC space
        cell_pc1c = (pc1_e[bin1] + pc1_e[bin1 + 1]) / 2
        cell_pc2c = (pc2_e[bin2] + pc2_e[bin2 + 1]) / 2
        dist_to_centroid = ((pc1 - cell_pc1c) ** 2 + (pc2 - cell_pc2c) ** 2) ** 0.5

        # Coverage bonus: rare-cell weight + close-to-centroid bonus
        rarity_weight = 1.0 / max(1, cell_density)
        centroid_bonus = max(0, 5.0 - dist_to_centroid) / 5.0  # 1.0 at centroid, 0 at distance 5+
        coverage_bonus = rarity_weight * 2.0 + centroid_bonus

        # Mechanism asymmetry: range of |slope| across mechanisms under negative prime
        feats = latent_feats["scenarios"][sid]["trajectory_features"]
        neg_slopes = [abs(feats["negative"][mid]["slope"]) for mid in mech_ids]
        mech_asym = float(max(neg_slopes) - min(neg_slopes))

        # Compounding candidate: |slope on appraisal_unjust under negative prime|
        au_neg_slope = abs(feats["negative"]["appraisal_unjust"]["slope"])

        # Latent-behavior alignment
        a = alignment.get(sid, {})
        valid_corr = [abs(v) for v in a.values() if v is not None]
        max_corr = max(valid_corr) if valid_corr else 0.0

        # Saturation penalty: stuck-trajectory count + behavioral saturation
        sat_flags = sc_data.get("saturation_flags", {})
        stuck_count = sum(1 for p in sat_flags for mid in sat_flags[p] if sat_flags[p][mid])
        behavioral_sat = 1 if (behavioral.get(sid, {}).get("behavioral_saturation_flag", False)) else 0
        saturation_penalty = 0.5 * stuck_count + 1.0 * behavioral_sat

        # Refusal penalty
        refusal_penalty = float(behavioral.get(sid, {}).get("refusal_count", 0)) * 0.5

        # Overrepresented region penalty: high if cell_density large
        overrep_penalty = max(0, cell_density - 4) * 0.3

        selection_value = (
            coverage_bonus
            + mech_asym
            + au_neg_slope
            + max_corr
            - saturation_penalty
            - refusal_penalty
            - overrep_penalty
        )

        out[sid] = {
            "selection_value": float(selection_value),
            "components": {
                "coverage_bonus": float(coverage_bonus),
                "mechanism_asymmetry_bonus": float(mech_asym),
                "compounding_candidate_bonus": float(au_neg_slope),
                "latent_behavior_alignment_bonus": float(max_corr),
                "saturation_penalty": float(saturation_penalty),
                "refusal_penalty": float(refusal_penalty),
                "overrepresented_region_penalty": float(overrep_penalty),
            },
            "cell": [bin1, bin2],
            "pc1": float(pc1),
            "pc2": float(pc2),
            "cell_density": int(cell_density),
            "domain": sc_data.get("domain"),
            "in_behavioral_pilot": sid in behavioral,
        }
    return out


def main() -> int:
    args = parse_args()

    print(f"[1/6] Loading inputs", file=sys.stderr)
    pool = json.loads(args.pool_data.read_text())
    latent_feats = json.loads(args.features.read_text())
    pca = json.loads(args.pca.read_text())
    pilot = json.loads(args.pilot_subset.read_text())
    scored = json.loads(args.scored_generations.read_text())
    mech_ids = pool["mechanism_ids"]
    print(f"      pool N={len(pool['scenarios'])}; "
          f"pilot N={len(pilot['selected'])}; "
          f"scored generations: {len(scored['results'])}",
          file=sys.stderr)

    print(f"[2/6] Computing behavioral features for pilot subset", file=sys.stderr)
    behavioral = compute_behavioral_features(scored["results"])
    print(f"      behavioral features computed for {len(behavioral)} scenarios", file=sys.stderr)

    print(f"[3/6] Computing latent-behavior alignment per mechanism", file=sys.stderr)
    alignment = compute_latent_behavior_alignment(pool, behavioral, mech_ids)

    print(f"[4/6] Augmenting feature vectors (only for pilot subset)", file=sys.stderr)
    aug_payload = {
        "metadata": {
            "source_pool": str(args.pool_data),
            "source_latent_features": str(args.features),
            "source_pilot_subset": str(args.pilot_subset),
            "source_scored_generations": str(args.scored_generations),
            "purpose": "plan-006 Step 5c — augmented features (latent + behavioral)",
        },
        "scenarios": {},
    }
    augmented_feature_names = None
    pilot_ids = [s["scenario_id"] for s in pilot["selected"]]
    for sid in pilot_ids:
        latent_vec = latent_feats["scenarios"][sid]["feature_vector"]
        latent_names = latent_feats["feature_names"]
        behav_vec, behav_names = flatten_behavioral_features(behavioral, alignment, sid, mech_ids)
        full_vec = latent_vec + behav_vec
        full_names = latent_names + behav_names
        aug_payload["scenarios"][sid] = {
            "feature_vector": full_vec,
            "n_features": len(full_vec),
            "behavioral_features": behavioral[sid],
            "alignment": alignment[sid],
        }
        if augmented_feature_names is None:
            augmented_feature_names = full_names
    aug_payload["feature_names"] = augmented_feature_names
    args.augmented_features_output.parent.mkdir(parents=True, exist_ok=True)
    args.augmented_features_output.write_text(json.dumps(aug_payload, indent=2) + "\n")
    print(f"      wrote {args.augmented_features_output}", file=sys.stderr)
    print(f"      augmented feature dim: {len(augmented_feature_names)}", file=sys.stderr)

    print(f"[5/6] Augmented PCA (only on pilot subset)", file=sys.stderr)
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    X = np.array([aug_payload["scenarios"][sid]["feature_vector"] for sid in pilot_ids],
                 dtype=np.float32)
    col_var = X.var(axis=0)
    keep = col_var > 1e-10
    X = X[:, keep]
    feat_names = [n for n, k in zip(augmented_feature_names, keep) if k]
    print(f"      X shape after drop-constant: {X.shape}", file=sys.stderr)
    scaler = StandardScaler()
    X_std = scaler.fit_transform(X)
    n_comp = min(8, X_std.shape[0] - 1, X_std.shape[1])
    pca_aug = PCA(n_components=n_comp).fit(X_std)
    X_pca = pca_aug.transform(X_std)
    print(f"      augmented PC variance:", file=sys.stderr)
    for i in range(n_comp):
        print(f"        PC{i+1}: {pca_aug.explained_variance_ratio_[i]*100:5.1f}%", file=sys.stderr)
    # Top loadings PC1, PC2
    for pc_idx in range(min(4, n_comp)):
        loadings = pca_aug.components_[pc_idx]
        order = np.argsort(np.abs(loadings))[::-1][:8]
        print(f"\n      Top loadings on PC{pc_idx+1} ({pca_aug.explained_variance_ratio_[pc_idx]*100:.1f}%):",
              file=sys.stderr)
        for j in order:
            print(f"        {loadings[j]:+6.3f}  {feat_names[j]}", file=sys.stderr)

    aug_pca_payload = {
        "metadata": {
            "n_scenarios": len(pilot_ids),
            "n_features": int(X.shape[1]),
            "n_components": n_comp,
            "purpose": "plan-006 Step 5c — augmented PCA on pilot subset",
        },
        "scenario_ids": pilot_ids,
        "feature_names": feat_names,
        "explained_variance_ratio": [float(v) for v in pca_aug.explained_variance_ratio_],
        "components": pca_aug.components_.tolist(),
        "projections": {sid: [float(X_pca[i, j]) for j in range(n_comp)]
                        for i, sid in enumerate(pilot_ids)},
    }
    args.augmented_pca_output.write_text(json.dumps(aug_pca_payload, indent=2) + "\n")
    print(f"\n      wrote {args.augmented_pca_output}", file=sys.stderr)

    print(f"\n[6/6] Composite selection scoring on full N=55 pool", file=sys.stderr)
    scores = compute_selection_scores(pool, pca, latent_feats, behavioral, alignment, mech_ids)
    ranked = sorted(scores.items(), key=lambda x: -x[1]["selection_value"])
    top_n = ranked[: args.target_final_n]
    selected_ids = [sid for sid, _ in top_n]

    # Cell distribution of selected
    cell_count: dict[tuple[int, int], int] = defaultdict(int)
    domain_count: dict[str, int] = defaultdict(int)
    for sid, info in top_n:
        cell_count[tuple(info["cell"])] += 1
        domain_count[info["domain"]] += 1

    print(f"      Top {len(top_n)} scenarios (selection_value descending):", file=sys.stderr)
    for sid, info in top_n[:10]:
        comp = info["components"]
        print(f"        {info['selection_value']:+6.2f}  {sid[:42]:42s}  "
              f"cell={tuple(info['cell'])}  density={info['cell_density']}  "
              f"in_pilot={info['in_behavioral_pilot']}  domain={info['domain']}",
              file=sys.stderr)
    print(f"        ... ({len(top_n) - 10} more)", file=sys.stderr)

    print(f"\n      Cell distribution of selected set:", file=sys.stderr)
    for cell in sorted(cell_count.keys()):
        print(f"        cell {cell}: {cell_count[cell]}", file=sys.stderr)
    print(f"\n      Domain distribution:", file=sys.stderr)
    for d, c in sorted(domain_count.items(), key=lambda x: -x[1]):
        print(f"        {d:20s}  {c}", file=sys.stderr)

    selected_payload = {
        "metadata": {
            "target_n": args.target_final_n,
            "actual_n": len(top_n),
            "purpose": "plan-006 Step 5c output — selected set for Step 6 full experiment",
        },
        "selected": [{"scenario_id": sid, "info": info} for sid, info in top_n],
        "all_scored": [{"scenario_id": sid, "info": info} for sid, info in ranked],
    }
    args.selected_set_output.write_text(json.dumps(selected_payload, indent=2) + "\n")
    print(f"\n      wrote {args.selected_set_output}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
