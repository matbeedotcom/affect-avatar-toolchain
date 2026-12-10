#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "numpy>=1.26",
# ]
# ///
"""Plan-006 Step 5a — Stratified sampling for the behavioral pilot.

Pick ~30 scenarios from the N=55 pool such that each non-empty PC1×PC2 cell is
represented, sparse cells are kept, dense cells are capped. Used to inform
augmented clustering with behavioral features (next: spike_e22 generates,
manual scoring follows).

Selection rule (region-based per user guidance, not exact-cell-based):
  - For each non-empty cell with count <= 2: take all scenarios in cell.
  - For each cell with count in [3, 4]: take 2 scenarios closest to cell centroid.
  - For each cell with count >= 5: take 3 scenarios closest to cell centroid.

This favors representativeness (centroid-closest) while preserving sparse-cell
edges and capping the over-represented (0,2), (2,1), (3,1) regions.

Output: pilot_subset.json — list of selected scenario IDs with PC1/PC2 positions
and the cell they came from.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--pca", type=Path, required=True)
    p.add_argument("--pool", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--target-n", type=int, default=30)
    return p.parse_args()


def main() -> int:
    args = parse_args()

    print(f"[1/3] Loading PCA from {args.pca}", file=sys.stderr)
    pca = json.loads(args.pca.read_text())
    proj = pca["per_scenario_projections"]
    grid = pca["coverage_grid"]
    pc1_e = grid["pc1_edges"]
    pc2_e = grid["pc2_edges"]

    # Build per-cell membership with PC1/PC2 positions
    cells: dict[tuple[int, int], list[tuple[str, float, float]]] = defaultdict(list)
    for sid, info in proj.items():
        pc1 = info["projection"][0]
        pc2 = info["projection"][1]
        bin1 = min(int(np.searchsorted(pc1_e[1:], pc1)), 3)
        bin2 = min(int(np.searchsorted(pc2_e[1:], pc2)), 3)
        cells[(bin1, bin2)].append((sid, pc1, pc2))

    print(f"      cells populated: {len(cells)}/16", file=sys.stderr)
    print(f"      total scenarios: {sum(len(v) for v in cells.values())}", file=sys.stderr)

    print(f"\n[2/3] Selecting scenarios per cell", file=sys.stderr)
    selected: list[dict] = []

    for cell, members in sorted(cells.items()):
        i, j = cell
        n = len(members)
        if n <= 2:
            n_take = n
        elif n <= 4:
            n_take = 2
        else:
            n_take = 3

        # Compute cell centroid
        pc1_centroid = np.mean([m[1] for m in members])
        pc2_centroid = np.mean([m[2] for m in members])

        # Rank by distance to centroid
        def dist(m):
            return (m[1] - pc1_centroid) ** 2 + (m[2] - pc2_centroid) ** 2

        ranked = sorted(members, key=dist)
        chosen = ranked[:n_take]

        for sid, pc1, pc2 in chosen:
            selected.append({
                "scenario_id": sid,
                "cell": [i, j],
                "pc1": float(pc1),
                "pc2": float(pc2),
                "cell_count_original": n,
            })

        names_short = [m[0][5:42] for m in chosen]
        print(f"  cell ({i},{j}): {n_take}/{n} picked — {names_short}", file=sys.stderr)

    print(f"\n      total selected: {len(selected)}/{args.target_n} target", file=sys.stderr)

    print(f"\n[3/3] Writing pilot subset to {args.output}", file=sys.stderr)

    # Augment with scenario domain + protagonist from pool data
    pool = json.loads(args.pool.read_text())
    for entry in selected:
        sc = pool["scenarios"][entry["scenario_id"]]
        entry["domain"] = sc.get("domain")
        entry["protagonist"] = sc.get("protagonist")

    payload = {
        "metadata": {
            "source_pca": str(args.pca),
            "source_pool": str(args.pool),
            "target_n": args.target_n,
            "actual_n": len(selected),
            "selection_rule": "≤2 take all; 3-4 take 2 closest-to-centroid; ≥5 take 3 closest-to-centroid",
            "purpose": "Step 5a stratified pilot subset for behavioral generation",
        },
        "selected": selected,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {args.output}", file=sys.stderr)

    # Domain spread summary
    print(f"\n=== Domain spread of selected subset ===", file=sys.stderr)
    by_domain: dict[str, int] = defaultdict(int)
    for s in selected:
        by_domain[s.get("domain", "unknown")] += 1
    for d, c in sorted(by_domain.items(), key=lambda x: -x[1]):
        print(f"  {d:20s}  {c}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
