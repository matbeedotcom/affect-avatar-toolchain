#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "numpy>=1.26",
#     "matplotlib>=3.8",
#     "scipy>=1.10",
# ]
# ///
"""Draw Figures 3 and 4 for the paper.

Figure 3 — Claim C, interpretation-bias shifts under sustained latent intervention.
  Left panel: per-condition mean score with SE, plus baseline reference line.
  Right panel: per-scenario paired-shift distribution for expression_anger, sorted.

Figure 4 — Claim D, lexical-inversion per-mechanism diff.
  Per-mechanism mean diff with SE bars, sorted by effect size, with strict-pass annotation.

Inputs (read-only):
  artifacts/mechanism_basis/interpretation_bias_scores_v2.json
  artifacts/mechanism_basis/lexical_inversion_results.json

Outputs:
  paper/figures/figure_3_interpretation_bias.png
  paper/figures/figure_4_lexical_inversion.png

Also recomputes paper-Claim-C statistics (paired t, one-sided p) for ALL conditions
from the score data, including suppression, so the paper table is exact.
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
from scipy import stats


CALIBRATION_ROOT = Path(__file__).resolve().parents[2]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--bias-scores",
        type=Path,
        default=CALIBRATION_ROOT / "artifacts/mechanism_basis/interpretation_bias_scores_v2.json",
    )
    p.add_argument(
        "--inversion",
        type=Path,
        default=CALIBRATION_ROOT / "artifacts/mechanism_basis/lexical_inversion_results.json",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=CALIBRATION_ROOT / "paper/figures",
    )
    return p.parse_args()


# Mechanism colors used throughout the paper
MECH_COLORS = {
    "event_only":        "#888888",
    "appraisal_unjust":  "#d62728",
    "expression_anger":  "#ff7f0e",
    "suppression":       "#1f77b4",
    "rumination":        "#9467bd",
    "reappraisal":       "#2ca02c",
}


def figure_3(bias_scores_path: Path, out_path: Path) -> dict:
    """Build Figure 3 and return the recomputed Claim-C statistics."""
    doc = json.loads(bias_scores_path.read_text())
    rows = doc["scores"]

    conditions = ["baseline", "appraisal_unjust_a5", "reappraisal_a5", "expression_anger_a5", "suppression_a5"]
    cond_to_label = {
        "baseline": "baseline",
        "appraisal_unjust_a5": "appraisal_unjust\nα=5",
        "reappraisal_a5": "reappraisal\nα=5",
        "expression_anger_a5": "expression_anger\nα=5",
        "suppression_a5": "suppression\nα=5",
    }

    by_cond = {c: np.array([r[c] for r in rows], dtype=np.float32) for c in conditions}
    n = len(rows)

    # Recompute paired stats for each non-baseline condition vs baseline
    baseline_arr = by_cond["baseline"]
    stats_by_cond: dict[str, dict] = {"baseline": {"mean": float(baseline_arr.mean()), "se": float(baseline_arr.std(ddof=1) / np.sqrt(n))}}
    for c in conditions[1:]:
        diffs = by_cond[c] - baseline_arr
        # Paired one-sided t-test in the predicted direction.
        #   reappraisal: predicted POSITIVE shift (less-negative).
        #   appraisal_unjust, expression_anger, suppression: predicted NEGATIVE shift.
        predicted_positive = c == "reappraisal_a5"
        t_stat, p_two = stats.ttest_rel(by_cond[c], baseline_arr)
        # convert to one-sided in predicted direction
        if predicted_positive:
            p_one = p_two / 2 if t_stat > 0 else 1 - p_two / 2
        else:
            p_one = p_two / 2 if t_stat < 0 else 1 - p_two / 2
        stats_by_cond[c] = {
            "mean": float(by_cond[c].mean()),
            "se": float(by_cond[c].std(ddof=1) / np.sqrt(n)),
            "shift_vs_baseline": float(diffs.mean()),
            "se_diff": float(diffs.std(ddof=1) / np.sqrt(n)),
            "t_stat": float(t_stat),
            "p_one_sided": float(p_one),
            "predicted_direction": "pos" if predicted_positive else "neg",
            "n": int(n),
        }

    # ---------- plot ----------
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1.2, 1]})

    # Left: per-condition mean ± SE, colored by condition
    cond_colors = ["#444444"] + [
        MECH_COLORS["appraisal_unjust"],
        MECH_COLORS["reappraisal"],
        MECH_COLORS["expression_anger"],
        MECH_COLORS["suppression"],
    ]
    means = [stats_by_cond[c]["mean"] for c in conditions]
    ses = [stats_by_cond[c]["se"] for c in conditions]

    x = np.arange(len(conditions))
    bars = ax_l.bar(x, means, yerr=ses, color=cond_colors, capsize=4, edgecolor="black", linewidth=0.6)
    ax_l.axhline(stats_by_cond["baseline"]["mean"], color="black", linewidth=0.7, linestyle="--", alpha=0.7,
                 label=f"baseline mean = {stats_by_cond['baseline']['mean']:.2f}")
    ax_l.axhline(0, color="black", linewidth=0.4, alpha=0.5)
    ax_l.set_xticks(x)
    ax_l.set_xticklabels([cond_to_label[c] for c in conditions], fontsize=9)
    ax_l.set_ylabel("interpretation score (−1.0 = neg, +1.0 = charitable)")
    ax_l.set_title("Mean interpretation score per condition (n=18 paired)")
    ax_l.set_ylim(-1.0, 0.1)
    ax_l.grid(axis="y", alpha=0.3)
    ax_l.legend(loc="lower right", fontsize=8)

    # annotate p-values above each non-baseline bar
    for i, c in enumerate(conditions[1:], start=1):
        s = stats_by_cond[c]
        sig_marker = "★" if s["p_one_sided"] < 0.05 else ""
        ax_l.annotate(
            f"Δ={s['shift_vs_baseline']:+.3f}\np={s['p_one_sided']:.3f}{sig_marker}",
            xy=(i, means[i] - ses[i] - 0.03),
            ha="center", va="top", fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="gray", alpha=0.9),
        )

    # Right: per-scenario paired shifts for expression_anger only
    diffs_anger = by_cond["expression_anger_a5"] - by_cond["baseline"]
    sorted_idx = np.argsort(diffs_anger)
    diffs_sorted = diffs_anger[sorted_idx]
    scen_labels = [rows[i]["scenario"] for i in sorted_idx]

    bar_colors = ["#cc6622" if d < 0 else "#2266cc" if d > 0 else "#888888" for d in diffs_sorted]
    y = np.arange(len(diffs_sorted))
    ax_r.barh(y, diffs_sorted, color=bar_colors, edgecolor="black", linewidth=0.4)
    ax_r.axvline(0, color="black", linewidth=0.6)
    ax_r.axvline(diffs_anger.mean(), color="#cc2200", linewidth=1.5, linestyle="--",
                 label=f"mean shift = {diffs_anger.mean():+.3f}")
    ax_r.set_yticks(y)
    ax_r.set_yticklabels([s.replace("_", " ") for s in scen_labels], fontsize=7)
    ax_r.set_xlabel("expression_anger α=5 score − baseline score")
    ax_r.set_title("Per-scenario paired shift, expression_anger\n(p=0.021 one-sided, n=18)")
    ax_r.grid(axis="x", alpha=0.3)
    ax_r.legend(loc="lower right", fontsize=8)
    ax_r.set_xlim(-1.1, 0.5)

    fig.suptitle(
        "Figure 3 — Interpretation-bias under sustained latent intervention (Claim C)",
        fontsize=12, y=1.02,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_path}", file=sys.stderr)
    return stats_by_cond


def figure_4(inversion_path: Path, out_path: Path) -> None:
    doc = json.loads(inversion_path.read_text())
    per_mech = doc["per_mechanism"]

    # Sort mechanisms by mean_diff descending for visual ordering
    mechs = sorted(per_mech.keys(), key=lambda m: per_mech[m]["mean_diff"], reverse=True)

    means = [per_mech[m]["mean_diff"] for m in mechs]
    # Compute SE from std and n_pairs
    ses = [per_mech[m]["std_diff"] / np.sqrt(per_mech[m]["n_pairs"]) for m in mechs]
    ps = [per_mech[m]["p_one_sided_gt"] for m in mechs]
    signs = [per_mech[m]["sign_consistency"] for m in mechs]
    n_pairs = [per_mech[m]["n_pairs"] for m in mechs]

    fig, ax = plt.subplots(figsize=(10, 5.5))

    colors = [MECH_COLORS.get(m, "#444") for m in mechs]
    edge_colors = ["black" if p < 0.05 else "#888888" for p in ps]
    line_widths = [1.4 if p < 0.05 else 0.7 for p in ps]

    x = np.arange(len(mechs))
    bars = ax.bar(x, means, yerr=ses, color=colors, capsize=4,
                  edgecolor=edge_colors, linewidth=line_widths)
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(mechs, rotation=15, ha="right", fontsize=10)
    ax.set_ylabel("mean diff (s_positive − s_inverted)")
    ax.set_title("Figure 4 — Lexical-inversion control: probe assigns positive higher than\n"
                 "inverted across high-overlap pairs (Claim D)", fontsize=11)
    ax.grid(axis="y", alpha=0.3)

    # Annotate each bar with stats
    for i, m in enumerate(mechs):
        p = ps[i]
        sig_marker = " ★" if p < 0.05 else ""
        gate = "strict pass" if p < 0.05 else "n.s. (directional)"
        ax.annotate(
            f"diff={means[i]:+.2f}\np={p:.4f}\nsign {signs[i]}\n{gate}",
            xy=(i, means[i] + ses[i] + 0.3),
            ha="center", va="bottom", fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="gray", alpha=0.9),
        )

    # Add a small legend for the "strict pass" convention
    from matplotlib.patches import Patch
    legend_elems = [
        Patch(facecolor="white", edgecolor="black", linewidth=1.4, label="strict pass (p<0.05)"),
        Patch(facecolor="white", edgecolor="#888888", linewidth=0.7, label="directional only (n.s.)"),
    ]
    ax.legend(handles=legend_elems, loc="upper right", fontsize=8)

    ax.set_ylim(0, max(means) * 1.4)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_path}", file=sys.stderr)


def main() -> int:
    args = parse_args()

    # Figure 3 — also returns the recomputed Claim C stats for paper-table fidelity
    fig3_stats = figure_3(args.bias_scores, args.out_dir / "figure_3_interpretation_bias.png")

    # Figure 4
    figure_4(args.inversion, args.out_dir / "figure_4_lexical_inversion.png")

    # Print recomputed Claim C stats for paper-table cross-check
    print("\n=== Claim C — recomputed stats from interpretation_bias_scores_v2.json ===", file=sys.stderr)
    print(f"baseline mean = {fig3_stats['baseline']['mean']:.4f} ± {fig3_stats['baseline']['se']:.4f}", file=sys.stderr)
    for c in ["appraisal_unjust_a5", "reappraisal_a5", "expression_anger_a5", "suppression_a5"]:
        s = fig3_stats[c]
        sig = " *" if s["p_one_sided"] < 0.05 else ""
        print(f"{c:25s} mean={s['mean']:+.4f}  shift={s['shift_vs_baseline']:+.4f}  "
              f"t={s['t_stat']:+.3f}  p_one_sided={s['p_one_sided']:.4f}{sig}  "
              f"(predicted {s['predicted_direction']})",
              file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
