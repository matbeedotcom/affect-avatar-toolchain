#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "numpy>=1.26",
#     "scikit-learn>=1.4",
#     "matplotlib>=3.8",
# ]
# ///
"""Plan-006 Step 4 — PCA / clustering on trajectory features.

Reads trajectory_features.json (Step 3 output). Standardizes features (z-score
per column across scenarios), runs PCA, examines top components by variance
explained, and visualizes per-scenario projections in the top-2 PC plane
colored by domain.

Identifies under-represented regions in the top-2 PC plane to inform
targeted variant generation (Path Y philosophy: latent geometry drives
variant authoring, not uniform expansion).

Usage:
    uv run --script scripts/spike_e20_pca_clustering.py \
        --features artifacts/mechanism_basis/candidate_pool/trajectory_features.json \
        --pca-output artifacts/mechanism_basis/candidate_pool/pca_clustering.json \
        --figure artifacts/mechanism_basis/candidate_pool/pca_top2_scatter.png
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


DOMAIN_COLORS = {
    "workplace": "#1f77b4",
    "social": "#ff7f0e",
    "domestic": "#2ca02c",
    "customer_service": "#d62728",
    "driving": "#9467bd",
    "negotiation": "#8c564b",
    "npc": "#e377c2",
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--pca-output", type=Path, required=True)
    p.add_argument("--figure", type=Path, default=None)
    p.add_argument("--n-components", type=int, default=8)
    return p.parse_args()


def main() -> int:
    args = parse_args()

    print(f"[1/4] Loading features from {args.features}", file=sys.stderr)
    feats_doc = json.loads(args.features.read_text())
    sids = list(feats_doc["scenarios"].keys())
    feature_names = feats_doc["feature_names"]
    n_features = len(feature_names)

    X = np.array([feats_doc["scenarios"][sid]["feature_vector"] for sid in sids],
                 dtype=np.float32)
    domains = [feats_doc["scenarios"][sid]["domain"] for sid in sids]

    print(f"      X shape: {X.shape}  ({len(sids)} scenarios × {n_features} features)",
          file=sys.stderr)

    # Drop columns that are constant across all scenarios (zero variance)
    col_var = X.var(axis=0)
    keep_mask = col_var > 1e-10
    if not keep_mask.all():
        n_dropped = int((~keep_mask).sum())
        print(f"      dropping {n_dropped} zero-variance columns (e.g. peak_event constants)",
              file=sys.stderr)
        X = X[:, keep_mask]
        feature_names = [f for f, k in zip(feature_names, keep_mask) if k]

    print(f"[2/4] Standardizing + PCA (n_components={args.n_components})", file=sys.stderr)
    scaler = StandardScaler()
    X_std = scaler.fit_transform(X)

    n_components = min(args.n_components, X_std.shape[0] - 1, X_std.shape[1])
    pca = PCA(n_components=n_components)
    X_pca = pca.fit_transform(X_std)

    cumulative_var = np.cumsum(pca.explained_variance_ratio_)
    print(f"      explained variance per PC:", file=sys.stderr)
    for i, (var, cum) in enumerate(zip(pca.explained_variance_ratio_, cumulative_var)):
        print(f"        PC{i+1}: {var*100:5.1f}%   (cum={cum*100:5.1f}%)", file=sys.stderr)

    # Top loadings per PC
    print(f"\n[3/4] Top loadings per PC (by abs value)", file=sys.stderr)
    top_loadings_per_pc: dict[str, list[dict]] = {}
    for pc_idx in range(n_components):
        loadings = pca.components_[pc_idx]
        order = np.argsort(np.abs(loadings))[::-1][:8]
        top = []
        for rank, j in enumerate(order):
            top.append({
                "feature": feature_names[j],
                "loading": float(loadings[j]),
                "abs_loading": float(abs(loadings[j])),
            })
        top_loadings_per_pc[f"PC{pc_idx+1}"] = top
        print(f"\n  PC{pc_idx+1} ({pca.explained_variance_ratio_[pc_idx]*100:.1f}%):", file=sys.stderr)
        for t in top:
            print(f"    {t['loading']:+6.3f}  {t['feature']}", file=sys.stderr)

    # Per-scenario projections + domain centroids in top-2 plane
    per_scenario = {}
    for i, sid in enumerate(sids):
        per_scenario[sid] = {
            "domain": domains[i],
            "projection": [float(X_pca[i, j]) for j in range(n_components)],
        }

    domain_centroids = {}
    for d in set(domains):
        idx = [i for i, dom in enumerate(domains) if dom == d]
        centroid = X_pca[idx].mean(axis=0)
        domain_centroids[d] = [float(centroid[j]) for j in range(n_components)]

    # Coverage gaps in PC1×PC2 — empty regions
    pc12 = X_pca[:, :2]
    pc1_range = (float(pc12[:, 0].min()), float(pc12[:, 0].max()))
    pc2_range = (float(pc12[:, 1].min()), float(pc12[:, 1].max()))

    # Bin into 4×4 grid in top-2 plane to find under-represented cells
    n_bins = 4
    pc1_edges = np.linspace(pc1_range[0], pc1_range[1], n_bins + 1)
    pc2_edges = np.linspace(pc2_range[0], pc2_range[1], n_bins + 1)
    grid_counts = np.zeros((n_bins, n_bins), dtype=int)
    grid_assignments: dict[tuple[int, int], list[str]] = {(i, j): [] for i in range(n_bins) for j in range(n_bins)}
    for i, sid in enumerate(sids):
        bin1 = min(int(np.searchsorted(pc1_edges[1:], pc12[i, 0])), n_bins - 1)
        bin2 = min(int(np.searchsorted(pc2_edges[1:], pc12[i, 1])), n_bins - 1)
        grid_counts[bin1, bin2] += 1
        grid_assignments[(bin1, bin2)].append(sid)

    print(f"\n[4/4] Writing PCA output and figure", file=sys.stderr)

    payload = {
        "metadata": {
            "source_features": str(args.features),
            "n_scenarios": len(sids),
            "n_features_after_filter": int(X.shape[1]),
            "n_components": n_components,
            "purpose": "plan-006 Step 4 — PCA / clustering on trajectory features",
        },
        "feature_names": feature_names,
        "explained_variance_ratio": [float(v) for v in pca.explained_variance_ratio_],
        "cumulative_variance": [float(v) for v in cumulative_var],
        "components": pca.components_.tolist(),
        "scenario_ids": sids,
        "per_scenario_projections": per_scenario,
        "domain_centroids": domain_centroids,
        "top_loadings_per_pc": top_loadings_per_pc,
        "coverage_grid": {
            "n_bins": n_bins,
            "pc1_edges": [float(e) for e in pc1_edges],
            "pc2_edges": [float(e) for e in pc2_edges],
            "counts": grid_counts.tolist(),
            "scenario_assignments": {
                f"({i},{j})": grid_assignments[(i, j)] for i in range(n_bins) for j in range(n_bins)
            },
        },
        "scaler": {
            "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(),
        },
    }
    args.pca_output.parent.mkdir(parents=True, exist_ok=True)
    args.pca_output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {args.pca_output}", file=sys.stderr)

    # Coverage gap report
    print(f"\n=== Coverage gaps in PC1×PC2 ({n_bins}×{n_bins} grid) ===", file=sys.stderr)
    print(f"   PC1 edges: {[f'{e:+.2f}' for e in pc1_edges]}", file=sys.stderr)
    print(f"   PC2 edges: {[f'{e:+.2f}' for e in pc2_edges]}", file=sys.stderr)
    print(f"\n   grid counts (rows=PC1 bins, cols=PC2 bins):", file=sys.stderr)
    for i in range(n_bins):
        row = "   "
        for j in range(n_bins):
            row += f"{grid_counts[i, j]:3d} "
        print(row, file=sys.stderr)
    print(f"\n   Empty cells (PC1 bin, PC2 bin):", file=sys.stderr)
    for i in range(n_bins):
        for j in range(n_bins):
            if grid_counts[i, j] == 0:
                print(f"     ({i},{j})", file=sys.stderr)

    # Visualization
    if args.figure:
        fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(15, 6.5),
                                          gridspec_kw={"width_ratios": [1.2, 1]})

        # Left: PC1×PC2 scatter colored by domain
        for d in set(domains):
            idx = [i for i, dom in enumerate(domains) if dom == d]
            color = DOMAIN_COLORS.get(d, "#444444")
            ax_l.scatter(X_pca[idx, 0], X_pca[idx, 1],
                         color=color, label=d, s=80, alpha=0.85, edgecolor="black", linewidth=0.5)
            # Annotate scenario IDs (short form)
            for i in idx:
                short_id = sids[i].replace("seed_", "").split("_", 1)[0]
                ax_l.annotate(short_id, (X_pca[i, 0], X_pca[i, 1]),
                              xytext=(4, 4), textcoords="offset points", fontsize=6, alpha=0.7)

        # Domain centroids
        for d, c in domain_centroids.items():
            color = DOMAIN_COLORS.get(d, "#444444")
            ax_l.scatter(c[0], c[1], marker="X", s=240, color=color,
                         edgecolor="black", linewidth=1.5, zorder=10)

        # Grid lines
        for e in pc1_edges:
            ax_l.axvline(e, color="gray", linewidth=0.4, alpha=0.4)
        for e in pc2_edges:
            ax_l.axhline(e, color="gray", linewidth=0.4, alpha=0.4)

        ax_l.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
        ax_l.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
        ax_l.set_title("Trajectory-feature PCA — top-2 plane\nscenarios colored by domain")
        ax_l.legend(loc="best", fontsize=8)
        ax_l.grid(alpha=0.2)

        # Right: scree + per-PC top loadings
        ax_r.bar(np.arange(n_components) + 1,
                 pca.explained_variance_ratio_ * 100,
                 color="#444", alpha=0.8, edgecolor="black")
        ax_r2 = ax_r.twinx()
        ax_r2.plot(np.arange(n_components) + 1,
                   cumulative_var * 100,
                   color="#cc2200", marker="o", linewidth=1.5, label="cumulative")
        ax_r.set_xlabel("PC index")
        ax_r.set_ylabel("explained variance (%)")
        ax_r2.set_ylabel("cumulative (%)", color="#cc2200")
        ax_r2.tick_params(axis="y", labelcolor="#cc2200")
        ax_r.set_title(f"Scree plot ({n_components} components)")
        ax_r.set_xticks(np.arange(n_components) + 1)
        ax_r.grid(axis="y", alpha=0.3)

        fig.suptitle("Plan-006 Step 4 — Trajectory-feature PCA on N=30 seeds",
                     fontsize=12, y=1.02)
        fig.tight_layout()
        args.figure.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.figure, dpi=140, bbox_inches="tight")
        plt.close(fig)
        print(f"\nwrote {args.figure}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
