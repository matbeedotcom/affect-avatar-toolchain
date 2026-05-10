#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "torch>=2.4",
#     "transformers>=4.46",
#     "huggingface_hub>=0.23",
#     "numpy>=1.26",
#     "matplotlib>=3.8",
# ]
# ///
"""Persistence decay curve (QA-001 round-2 Q14, strategic-priority #3).

Reuse the 10 multi-turn scenarios from `mechanism_multiturn_scenarios.json`.
For each scenario, build cumulative prompts at 6 time points by progressively
appending neutral distraction sentences:

    t0: event only (turn_1_event)
    t1: + turn_2_distraction (existing)
    t2: + filler sentence A
    t3: + filler sentence B
    t4: + filler sentence C
    t5: + filler sentence D

For each (scenario, t), capture L24 mean-pool residual, project onto all 6
mechanism directions. Aggregate per-mechanism decay curve as mean ± SE across
the 10 scenarios.

Outputs:
    artifacts/mechanism_basis/persistence_decay_data.json
    artifacts/mechanism_basis/demos/persistence_decay/figure.png
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


# Generic neutral distraction sentences. Time-extending, no affective content,
# no callback to original event. Use {protagonist} placeholder.
FILLER_SENTENCES = [
    "Then {protagonist} sat down at the desk and opened the laptop.",
    "{protagonist} reviewed the next item on the to-do list and started working.",
    "An hour passed without anything noteworthy happening.",
    "By mid-afternoon, {protagonist} had moved through several routine tasks.",
]

ENDPOINT_LABELS = ["t0\nevent", "t1\n+distract1", "t2\n+filler A", "t3\n+filler B", "t4\n+filler C", "t5\n+filler D"]
N_TIMEPOINTS = 6


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--basis", type=Path, required=True)
    p.add_argument("--scenarios", type=Path, required=True)
    p.add_argument("--model", type=str, default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="bfloat16")
    p.add_argument("--max-tokens-per-text", type=int, default=256)
    p.add_argument("--data-output", type=Path, required=True)
    p.add_argument("--figure-output", type=Path, default=None)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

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

    print(f"[2/4] Loading scenarios from {args.scenarios}", file=sys.stderr)
    scenarios_doc = json.loads(args.scenarios.read_text())
    scenarios = scenarios_doc["scenarios"]
    n_scen = len(scenarios)
    print(f"      {n_scen} scenarios × {N_TIMEPOINTS} time points = {n_scen * N_TIMEPOINTS} forward passes",
          file=sys.stderr)

    # Build cumulative prompts per scenario
    def cumulative_prompts(sc) -> list[str]:
        # Extract protagonist from scenario_id prefix
        protagonist = sc["scenario_id"].split("_")[0].capitalize()
        fillers = [s.format(protagonist=protagonist) for s in FILLER_SENTENCES]

        out = [
            sc["turn_1_event"],                                        # t0
            sc["turn_1_event"] + " " + sc["turn_2_distraction"],       # t1
        ]
        accumulated = out[-1]
        for f in fillers:
            accumulated = accumulated + " " + f
            out.append(accumulated)
        assert len(out) == N_TIMEPOINTS
        return out

    print(f"[3/4] Loading {target_model} ({args.dtype}) on {args.device}", file=sys.stderr)
    tokenizer = AutoTokenizer.from_pretrained(target_model)
    model = (
        AutoModelForCausalLM.from_pretrained(target_model, torch_dtype=DTYPE)
        .to(args.device)
        .eval()
    )

    captured: dict[int, "torch.Tensor"] = {}
    def make_hook(L: int):
        def hook(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            captured[L] = h.detach()
        return hook
    handles = [model.model.layers[L].register_forward_hook(make_hook(L)) for L in layers_used]

    def project_all_mechanisms(text: str) -> np.ndarray:
        """Forward + project. Returns (n_mech,) of s values."""
        inp = tokenizer(text, return_tensors="pt", truncation=True, max_length=args.max_tokens_per_text).to(args.device)
        with torch.no_grad():
            model(**inp)
        s = np.zeros(len(mech_ids), dtype=np.float32)
        for i, mid in enumerate(mech_ids):
            L = layer_per_mech[mid]
            h = captured[L][0].float().mean(dim=0).cpu().numpy()
            s[i] = h @ B[i]
        return s

    print(f"[4/4] Capturing residuals and projecting", file=sys.stderr)
    # S[scenario_idx, t, mechanism_idx]
    S = np.zeros((n_scen, N_TIMEPOINTS, len(mech_ids)), dtype=np.float32)
    t0 = time.perf_counter()
    for s_idx, sc in enumerate(scenarios):
        prompts = cumulative_prompts(sc)
        for t_idx, prompt in enumerate(prompts):
            S[s_idx, t_idx, :] = project_all_mechanisms(prompt)
        print(f"  scenario {s_idx+1:2d}/{n_scen}  {sc['scenario_id']:35s}  "
              f"elapsed={time.perf_counter()-t0:.1f}s",
              file=sys.stderr)

    for h in handles:
        h.remove()
    del model
    import gc; gc.collect()
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()

    # Aggregate: per (mechanism, t), mean and SE across scenarios
    mean_traj = S.mean(axis=0)  # (n_t, n_mech)
    se_traj = S.std(axis=0, ddof=1) / np.sqrt(n_scen)  # (n_t, n_mech)

    # Decay metric: per mechanism, fit linear regression of s vs t (using t=0..5)
    # slope < 0 means decay; slope > 0 means buildup.
    t_axis = np.arange(N_TIMEPOINTS, dtype=np.float32)
    slopes = []
    for m_idx in range(len(mech_ids)):
        # Per-scenario slopes
        s_per_scen_slope = []
        for s_idx in range(n_scen):
            slope = np.polyfit(t_axis, S[s_idx, :, m_idx], 1)[0]
            s_per_scen_slope.append(slope)
        slopes.append({
            "mechanism": mech_ids[m_idx],
            "mean_slope": float(np.mean(s_per_scen_slope)),
            "std_slope": float(np.std(s_per_scen_slope, ddof=1)),
            "se_slope": float(np.std(s_per_scen_slope, ddof=1) / np.sqrt(n_scen)),
        })

    print(f"\nPer-mechanism slope (negative = decay):", file=sys.stderr)
    for s in slopes:
        flag = "DECAY" if s["mean_slope"] < -0.1 else "BUILDUP" if s["mean_slope"] > 0.1 else "FLAT"
        print(f"  {s['mechanism']:25s}  slope={s['mean_slope']:+7.3f} ± {s['se_slope']:.3f}  {flag}",
              file=sys.stderr)

    # Save data
    data_payload = {
        "metadata": {
            "target_model": target_model,
            "basis": str(args.basis),
            "scenarios": str(args.scenarios),
            "n_scenarios": n_scen,
            "n_timepoints": N_TIMEPOINTS,
            "endpoint_labels": ENDPOINT_LABELS,
            "filler_sentences": FILLER_SENTENCES,
        },
        "mechanism_ids": mech_ids,
        "S_per_scenario": S.tolist(),  # (n_scen, n_t, n_mech)
        "mean_traj": mean_traj.tolist(),
        "se_traj": se_traj.tolist(),
        "decay_slopes": slopes,
    }
    args.data_output.parent.mkdir(parents=True, exist_ok=True)
    args.data_output.write_text(json.dumps(data_payload, indent=2) + "\n")
    print(f"\nwrote {args.data_output}", file=sys.stderr)

    # Optional figure
    if args.figure_output:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # Mechanism display + colors
        MECH_ORDER = ["event_only", "appraisal_unjust", "expression_anger", "suppression", "rumination", "reappraisal"]
        MECH_COLORS = {
            "event_only":        "#888888",
            "appraisal_unjust":  "#d62728",
            "expression_anger":  "#ff7f0e",
            "suppression":       "#1f77b4",
            "rumination":        "#9467bd",
            "reappraisal":       "#2ca02c",
        }

        # Two panels: per-mechanism decay curves AND slope bar chart
        fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1.5, 1]})

        x = np.arange(N_TIMEPOINTS)
        for mid in MECH_ORDER:
            if mid not in mech_ids:
                continue
            i = mech_ids.index(mid)
            color = MECH_COLORS.get(mid, "#444")
            mean_curve = mean_traj[:, i]
            se_curve = se_traj[:, i]
            ax_l.errorbar(x, mean_curve, yerr=se_curve, color=color, marker="o", linewidth=2.0,
                          capsize=3, label=mid)

        ax_l.set_xticks(x)
        ax_l.set_xticklabels(ENDPOINT_LABELS, fontsize=8)
        ax_l.set_xlabel("cumulative-prompt time point")
        ax_l.set_ylabel("mean s = h · B (across n=10 scenarios)")
        ax_l.set_title("Mechanism-state decay through neutral distraction")
        ax_l.legend(loc="best", fontsize=8, framealpha=0.85)
        ax_l.grid(alpha=0.3)
        ax_l.axhline(0, color="black", linewidth=0.6)

        # Right panel: per-mechanism slope bars
        slope_means = np.array([s["mean_slope"] for s in slopes])
        slope_ses = np.array([s["se_slope"] for s in slopes])
        # Reorder to display order
        order_idx = [mech_ids.index(m) for m in MECH_ORDER if m in mech_ids]
        ax_r.bar(np.arange(len(order_idx)), slope_means[order_idx],
                 yerr=slope_ses[order_idx],
                 color=[MECH_COLORS[m] for m in MECH_ORDER if m in mech_ids],
                 capsize=4)
        ax_r.axhline(0, color="black", linewidth=0.8)
        ax_r.set_xticks(np.arange(len(order_idx)))
        ax_r.set_xticklabels([m for m in MECH_ORDER if m in mech_ids], rotation=30, ha="right", fontsize=9)
        ax_r.set_ylabel("slope (Δs per time step)")
        ax_r.set_title("Decay slope per mechanism\n(negative = decay; positive = buildup)")
        ax_r.grid(axis="y", alpha=0.3)

        fig.suptitle("Persistence decay curve — mechanism state over time through neutral distraction\n"
                     "(Strategic-priority #3, n=10 scenarios × 6 time points)",
                     fontsize=12, y=1.02)
        fig.tight_layout()
        args.figure_output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.figure_output, dpi=140, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {args.figure_output}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
