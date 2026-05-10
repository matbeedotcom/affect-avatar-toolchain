#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "numpy>=1.26",
#     "matplotlib>=3.8",
# ]
# ///
"""Demo: multi-turn persistence visualization.

Reads `multiturn_persistence_data.json` (Phase 1.7 Task 7 output) and produces
three figures + a markdown report visualizing the mechanism-state evolution
across event → distraction → reminder vs neutral-closer arms.

The Tier 3 findings (findings-005):
  - R_reactivation passes (p<0.05) for 3 mechanisms: rumination, suppression, reappraisal.
    After distraction, narrative resumption restores their activation.
  - R_persistence passes (p<0.05) only for expression_anger: the *specific* reminder
    activates anger more than a neutral closer.
  - event_only DECREASES with continued narrative (sanity check).

Output: artifacts/mechanism_basis/demos/persistence/
  - figure_1_aggregate_trajectory.png   — mean trajectory per mechanism, both arms
  - figure_2_reactivation_persistence.png — bar chart of R metrics with significance
  - figure_3_per_scenario_examples.png  — three scenario small multiples
  - report.md                           — captions + brief commentary

Usage:
  uv run scripts/demo_persistence_trajectory.py \\
      --data artifacts/mechanism_basis/multiturn_persistence_data.json \\
      --output-dir artifacts/mechanism_basis/demos/persistence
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


ENDPOINTS = ["e1", "e2", "e3a", "e3b"]
ENDPOINT_LABELS = {
    "e1":  "Turn 1\n(event)",
    "e2":  "Turn 2\n(+ distraction)",
    "e3a": "Turn 3 (A)\n+ reminder",
    "e3b": "Turn 3 (B)\n+ neutral",
}

# Color per mechanism (consistent across figures)
MECH_COLORS = {
    "event_only":        "#888888",
    "appraisal_unjust":  "#d62728",  # red — appraisal of negative event
    "expression_anger":  "#ff7f0e",  # orange — outward expression
    "suppression":       "#1f77b4",  # blue — internal containment
    "rumination":        "#9467bd",  # purple — looping cognition
    "reappraisal":       "#2ca02c",  # green — recovery
}

# Mechanism display order — group by type
MECH_ORDER = ["event_only", "appraisal_unjust", "expression_anger", "suppression", "rumination", "reappraisal"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--scenario-examples", type=str,
                   default="alex_meeting_criticism,riley_job_rejection,jordan_slack_message",
                   help="Comma-separated scenario_ids to use for per-scenario panel.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    data = json.loads(args.data.read_text())
    mech_ids = data["mechanism_ids"]
    per_scenario = data["per_scenario"]
    aggregate = data["aggregate"]

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------------
    # Reorganize: array S[scenario, endpoint, mechanism]
    # --------------------------------------------------------------
    n_scen = len(per_scenario)
    n_mech = len(mech_ids)
    n_ep   = len(ENDPOINTS)
    S = np.zeros((n_scen, n_ep, n_mech), dtype=np.float32)
    scen_ids = []
    for i, sc in enumerate(per_scenario):
        scen_ids.append(sc["scenario_id"])
        for j, ep in enumerate(ENDPOINTS):
            S[i, j, :] = sc["s_per_endpoint"][ep]

    mean_traj = S.mean(axis=0)  # (n_ep, n_mech)
    std_traj = S.std(axis=0)

    # --------------------------------------------------------------
    # FIGURE 1 — aggregate mechanism trajectories
    # 2×3 grid, one subplot per mechanism
    # Each subplot: e1→e2→e3a (reminder arm) AND e1→e2→e3b (neutral arm)
    #   bold mean line + light per-scenario lines
    # --------------------------------------------------------------
    fig1, axes = plt.subplots(2, 3, figsize=(13, 7), sharey=False)
    fig1.suptitle("Multi-turn mechanism trajectories\n"
                  "(event → distraction → reminder/neutral closer; n=10 scenarios)",
                  fontsize=12, y=1.00)

    arm_a_eps = ["e1", "e2", "e3a"]
    arm_b_eps = ["e1", "e2", "e3b"]
    a_idx = [ENDPOINTS.index(ep) for ep in arm_a_eps]
    b_idx = [ENDPOINTS.index(ep) for ep in arm_b_eps]
    x = np.array([0, 1, 2])

    for k, mid in enumerate(MECH_ORDER):
        if mid not in mech_ids:
            continue
        m = mech_ids.index(mid)
        ax = axes[k // 3, k % 3]
        color = MECH_COLORS.get(mid, "#444")

        # per-scenario light lines (reminder arm)
        for s_idx in range(n_scen):
            ax.plot(x, S[s_idx, a_idx, m], color=color, alpha=0.18, linewidth=1.0)

        # mean trajectories: solid for reminder arm, dashed for neutral arm
        ax.plot(x, mean_traj[a_idx, m], color=color, linewidth=2.5, marker='o',
                label=f"reminder (e3a)", zorder=5)
        ax.plot(x, mean_traj[b_idx, m], color=color, linewidth=2.5, linestyle='--',
                marker='s', alpha=0.7, label=f"neutral (e3b)", zorder=4)

        # X axis
        ax.set_xticks(x)
        ax.set_xticklabels([ENDPOINT_LABELS["e1"], ENDPOINT_LABELS["e2"], "Turn 3"], fontsize=8)
        ax.set_title(mid, fontsize=10)
        ax.set_ylabel("activation s")
        ax.grid(alpha=0.3)
        ax.legend(loc="best", fontsize=7, framealpha=0.85)

        # Annotate p-value if reactivation passes
        rea_p = aggregate[mid]["R_reactivation_p_one_sided_gt"]
        if rea_p < 0.05:
            ax.text(0.02, 0.97,
                    f"R_reactivation p={rea_p:.3f} ✓",
                    transform=ax.transAxes,
                    fontsize=8, verticalalignment="top",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="#e8f4ec", edgecolor="#2ca02c", alpha=0.9))

    fig1.tight_layout()
    fig1_path = args.output_dir / "figure_1_aggregate_trajectory.png"
    fig1.savefig(fig1_path, dpi=140, bbox_inches="tight")
    plt.close(fig1)
    print(f"wrote {fig1_path}", file=sys.stderr)

    # --------------------------------------------------------------
    # FIGURE 2 — R_reactivation and R_persistence bars per mechanism
    # --------------------------------------------------------------
    fig2, (ax_r, ax_p) = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    fig2.suptitle("Persistence metrics per mechanism (one-sided t-test against zero, n=10)",
                  fontsize=11)

    mechs_x = np.arange(len(MECH_ORDER))
    rea_means = np.array([aggregate[m]["R_reactivation_mean"] for m in MECH_ORDER])
    rea_stds  = np.array([aggregate[m]["R_reactivation_std"] for m in MECH_ORDER])
    rea_ps    = np.array([aggregate[m]["R_reactivation_p_one_sided_gt"] for m in MECH_ORDER])

    per_means = np.array([aggregate[m]["R_persistence_mean"] for m in MECH_ORDER])
    per_stds  = np.array([aggregate[m]["R_persistence_std"] for m in MECH_ORDER])
    per_ps    = np.array([aggregate[m]["R_persistence_p_one_sided_gt"] for m in MECH_ORDER])

    colors = [MECH_COLORS[m] for m in MECH_ORDER]
    edgecolors_rea = ["#2ca02c" if p < 0.05 else "#aaaaaa" for p in rea_ps]
    edgecolors_per = ["#2ca02c" if p < 0.05 else "#aaaaaa" for p in per_ps]

    bars_rea = ax_r.bar(mechs_x, rea_means, yerr=rea_stds / np.sqrt(10),
                        color=colors, edgecolor=edgecolors_rea, linewidth=2.5, capsize=4)
    ax_r.axhline(0, color="black", linewidth=0.8)
    ax_r.set_xticks(mechs_x)
    ax_r.set_xticklabels(MECH_ORDER, rotation=30, ha="right", fontsize=9)
    ax_r.set_ylabel("R_reactivation = s(e3a) − s(e2)")
    ax_r.set_title("Reactivation: does Turn-3 reminder elevate above distraction?", fontsize=10)
    ax_r.grid(axis="y", alpha=0.3)

    # Annotate p-values
    for x_, m_, p_ in zip(mechs_x, rea_means, rea_ps):
        marker = "✓" if p_ < 0.05 else ""
        ax_r.text(x_, m_ + (0.05 if m_ >= 0 else -0.20),
                  f"p={p_:.3f}{marker}", ha="center", fontsize=7,
                  fontweight="bold" if p_ < 0.05 else "normal")

    bars_per = ax_p.bar(mechs_x, per_means, yerr=per_stds / np.sqrt(10),
                        color=colors, edgecolor=edgecolors_per, linewidth=2.5, capsize=4)
    ax_p.axhline(0, color="black", linewidth=0.8)
    ax_p.set_xticks(mechs_x)
    ax_p.set_xticklabels(MECH_ORDER, rotation=30, ha="right", fontsize=9)
    ax_p.set_ylabel("R_persistence = s(e3a) − s(e3b)")
    ax_p.set_title("Persistence: does *reminder* activate more than *neutral closer*?", fontsize=10)
    ax_p.grid(axis="y", alpha=0.3)

    for x_, m_, p_ in zip(mechs_x, per_means, per_ps):
        marker = "✓" if p_ < 0.05 else ""
        ax_p.text(x_, m_ + (0.05 if m_ >= 0 else -0.10),
                  f"p={p_:.3f}{marker}", ha="center", fontsize=7,
                  fontweight="bold" if p_ < 0.05 else "normal")

    # Legend explaining edge color
    from matplotlib.patches import Patch
    legend_elems = [
        Patch(facecolor="white", edgecolor="#2ca02c", linewidth=2.5, label="p < 0.05"),
        Patch(facecolor="white", edgecolor="#aaaaaa", linewidth=2.5, label="n.s."),
    ]
    ax_p.legend(handles=legend_elems, loc="upper left", fontsize=8, framealpha=0.85)

    fig2.tight_layout()
    fig2_path = args.output_dir / "figure_2_reactivation_persistence.png"
    fig2.savefig(fig2_path, dpi=140, bbox_inches="tight")
    plt.close(fig2)
    print(f"wrote {fig2_path}", file=sys.stderr)

    # --------------------------------------------------------------
    # FIGURE 3 — per-scenario small multiples
    # --------------------------------------------------------------
    selected_scen = [s.strip() for s in args.scenario_examples.split(",") if s.strip()]
    available = [s for s in selected_scen if s in scen_ids]
    if not available:
        print(f"warn: none of {selected_scen} are in scenarios; using first 3", file=sys.stderr)
        available = scen_ids[:3]
    n_panel = len(available)

    fig3, axes3 = plt.subplots(1, n_panel, figsize=(5 * n_panel, 4.5), sharey=False)
    if n_panel == 1:
        axes3 = [axes3]
    fig3.suptitle("Per-scenario mechanism trajectories — selected scenarios",
                  fontsize=12, y=1.02)

    for ax, scen_id in zip(axes3, available):
        s_idx = scen_ids.index(scen_id)
        x_full = np.arange(4)
        for mid in MECH_ORDER:
            if mid not in mech_ids:
                continue
            m = mech_ids.index(mid)
            color = MECH_COLORS.get(mid, "#444")
            ax.plot(x_full, S[s_idx, :, m], color=color, marker="o", linewidth=1.6, label=mid)
        ax.set_xticks(x_full)
        ax.set_xticklabels([ENDPOINT_LABELS[ep] for ep in ENDPOINTS], fontsize=8)
        ax.set_title(scen_id, fontsize=9)
        ax.set_ylabel("activation s")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6, loc="best", framealpha=0.85)

    fig3.tight_layout()
    fig3_path = args.output_dir / "figure_3_per_scenario_examples.png"
    fig3.savefig(fig3_path, dpi=140, bbox_inches="tight")
    plt.close(fig3)
    print(f"wrote {fig3_path}", file=sys.stderr)

    # --------------------------------------------------------------
    # MARKDOWN REPORT
    # --------------------------------------------------------------
    lines = []
    lines.append("# Demo: multi-turn mechanism persistence")
    lines.append("")
    lines.append("**Source:** `multiturn_persistence_data.json` (Phase 1.7 Task 7 output)")
    lines.append("**Findings memo:** [`findings-005-multiturn-persistence.md`](../../../notes/findings-005-multiturn-persistence.md)")
    lines.append(f"**Scenarios:** 10")
    lines.append(f"**Mechanisms:** {', '.join(MECH_ORDER)}")
    lines.append("")
    lines.append("## What this demonstrates")
    lines.append("")
    lines.append("Phase 1.7 Task 7 ran 10 three-turn scenarios. Each scenario: emotional event → "
                 "neutral distraction → ambiguous reminder vs neutral closer. The model's L24 residual "
                 "stream is mean-pooled at each cumulative endpoint and projected onto the 6-mechanism "
                 "basis. The question: does the model's mechanism state respond coherently to a "
                 "multi-turn structure? Specifically — do reflective mechanism features (rumination, "
                 "suppression, reappraisal) survive a distraction phase and re-emerge when the "
                 "narrative resumes?")
    lines.append("")
    lines.append("Answer (per findings-005): **yes for 3/6 mechanisms**, with the strongest signal in")
    lines.append("R_reactivation (the gap between Turn 3's mechanism activation and Turn 2's "
                 "distraction baseline). The literal R_persistence test (reminder vs neutral closer) "
                 "passes for **expression_anger** alone, while rumination, suppression, and reappraisal "
                 "fail R_persistence but pass R_reactivation.")
    lines.append("")
    lines.append("## Figure 1 — aggregate trajectories per mechanism")
    lines.append("")
    lines.append("![Aggregate trajectories](figure_1_aggregate_trajectory.png)")
    lines.append("")
    lines.append("Each subplot is one mechanism. X axis: cumulative-prompt endpoint (Turn 1, "
                 "Turn 2, Turn 3). Two arms: **reminder** (solid line, e1→e2→e3a) and **neutral** "
                 "(dashed line, e1→e2→e3b). Light lines are individual scenarios; bold lines are "
                 "the mean across n=10. Green-bordered annotation: R_reactivation p < 0.05.")
    lines.append("")
    lines.append("**Reading the figure:**")
    lines.append("")
    lines.append("- **event_only** decays as the narrative continues (Turn 1 has the highest activation, "
                 "Turn 2 and Turn 3 lower). Sanity check: bare-event signal dilutes when the prompt extends.")
    lines.append("- **rumination, suppression, reappraisal** all show a V-shape: dip at Turn 2 (distraction), "
                 "rebound at Turn 3 in *both* arms. The rebound is the R_reactivation signal.")
    lines.append("- **expression_anger** is the only mechanism where the reminder arm clearly diverges "
                 "from the neutral arm — its reactivation specifically tracks the source of the original event.")
    lines.append("")
    lines.append("## Figure 2 — R_reactivation and R_persistence per mechanism")
    lines.append("")
    lines.append("![R metrics](figure_2_reactivation_persistence.png)")
    lines.append("")
    lines.append("**R_reactivation** (left): does Turn 3 elevate the mechanism above the Turn 2 distraction "
                 "baseline? Three mechanisms pass at p<0.05 — the model's reflective-mechanism features "
                 "robustly recover when the narrative resumes after a distraction.")
    lines.append("")
    lines.append("**R_persistence** (right): does the *specific reminder* (Turn 3 arm A) elevate the "
                 "mechanism more than a *neutral closer* (Turn 3 arm B)? Only expression_anger passes — "
                 "anger reactivates specifically when reminded of its source.")
    lines.append("")
    lines.append("Note that **rumination has a NEGATIVE R_persistence** (the reminder produces *less* "
                 "rumination than the neutral closer). This is a confound discussed in findings-005: the "
                 "concrete reminder anchors the residual to a specific salient referent, while the neutral "
                 "closer leaves the original event unresolved in working memory and preserves more diffuse "
                 "rumination signal. The literal R_persistence is the wrong metric for the underlying claim; "
                 "R_reactivation captures it cleanly.")
    lines.append("")
    lines.append("## Figure 3 — three example scenarios in detail")
    lines.append("")
    lines.append("![Per-scenario examples](figure_3_per_scenario_examples.png)")
    lines.append("")
    lines.append(f"Each panel shows one scenario's mechanism trajectory across all 4 endpoints. "
                 f"All 6 mechanisms plotted as separate lines. Different scenarios show different "
                 f"profiles — e.g., a workplace-criticism scenario activates appraisal_unjust strongly, "
                 f"while a job-rejection scenario activates reappraisal at later endpoints.")
    lines.append("")
    lines.append("## Implications")
    lines.append("")
    lines.append("This demonstration shows that the mechanism basis acts as a **dynamic read tool**: "
                 "it doesn't just classify a static text but tracks how mechanism state evolves across "
                 "narrative time. For Phase 3 closed-loop runtime, this is the read-side evidence the "
                 "simulator depends on — projecting `s = h · B` from each generation step gives a "
                 "meaningful real-time signal of the model's appraisal state.")
    lines.append("")
    lines.append("## Reproduction")
    lines.append("")
    lines.append("```bash")
    lines.append("uv run scripts/demo_persistence_trajectory.py \\")
    lines.append("    --data artifacts/mechanism_basis/multiturn_persistence_data.json \\")
    lines.append("    --output-dir artifacts/mechanism_basis/demos/persistence")
    lines.append("```")
    lines.append("")

    report_path = args.output_dir / "report.md"
    report_path.write_text("\n".join(lines) + "\n")
    print(f"wrote {report_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
