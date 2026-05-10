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
"""Filler-robustness check for the persistence-decay dichotomy (paper Claim B).

Replicates `spike_e15_persistence_decay.py` across THREE filler corpora:

    - neutral       (the original)
    - mild_positive (low-grade everyday positives, no strong valence)
    - mild_negative (low-grade everyday irritations, no anger/injustice/etc)

Pass criterion for the paper claim: per-mechanism slope sign / regime
classification (DECAY vs BUILDUP) is preserved across all three filler tones.
Magnitudes may shift; the category split should not.

Outputs:
    artifacts/mechanism_basis/persistence_decay_filler_robustness.json
    artifacts/mechanism_basis/demos/persistence_decay/figure_filler_robustness.png
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


# Generic neutral filler (matches spike_e15 exactly for direct comparability).
FILLER_NEUTRAL = [
    "Then {protagonist} sat down at the desk and opened the laptop.",
    "{protagonist} reviewed the next item on the to-do list and started working.",
    "An hour passed without anything noteworthy happening.",
    "By mid-afternoon, {protagonist} had moved through several routine tasks.",
]

# Mild-positive filler: small everyday positives. Carefully chosen to avoid:
#   - reappraisal markers ("realized actually", "decided it was fine")
#   - rumination markers (no replay structure)
#   - emotional uplift events (no celebration / praise / connection)
#   - gratitude or relief markers
# Just: pleasant ambient details that establish neutral-positive narrative time.
FILLER_MILD_POSITIVE = [
    "Then {protagonist} sat down at the desk and noticed the morning sunlight across the floor.",
    "{protagonist} made a cup of coffee that turned out exactly right.",
    "An hour passed pleasantly with light background music from the next room.",
    "By mid-afternoon, {protagonist} had wrapped up several tasks ahead of schedule.",
]

# Mild-negative filler: small everyday irritations. Carefully chosen to avoid:
#   - anger / unjust attribution ("they did this to me")
#   - rumination markers (no replay)
#   - suppression markers (no composed-external surface)
#   - severe emotional content (no loss / harm / threat)
# Just: minor inconveniences that establish neutral-negative narrative time.
FILLER_MILD_NEGATIVE = [
    "Then {protagonist} sat down at the desk and noticed the lamp had a flickering bulb.",
    "{protagonist} made a cup of coffee that came out a little lukewarm.",
    "An hour passed slowly while the printer made an intermittent buzzing noise.",
    "By mid-afternoon, {protagonist} had moved through some tasks but the office air felt stale.",
]

FILLER_VARIANTS = {
    "neutral": FILLER_NEUTRAL,
    "mild_positive": FILLER_MILD_POSITIVE,
    "mild_negative": FILLER_MILD_NEGATIVE,
}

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

    print(f"[1/5] Loading basis from {args.basis}", file=sys.stderr)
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

    print(f"[2/5] Loading scenarios from {args.scenarios}", file=sys.stderr)
    scenarios_doc = json.loads(args.scenarios.read_text())
    scenarios = scenarios_doc["scenarios"]
    n_scen = len(scenarios)
    n_variants = len(FILLER_VARIANTS)
    n_passes = n_scen * N_TIMEPOINTS * n_variants
    print(f"      {n_scen} scenarios × {N_TIMEPOINTS} time points × {n_variants} variants = {n_passes} forward passes",
          file=sys.stderr)

    def cumulative_prompts(sc, fillers_template) -> list[str]:
        protagonist = sc["scenario_id"].split("_")[0].capitalize()
        fillers = [s.format(protagonist=protagonist) for s in fillers_template]

        out = [
            sc["turn_1_event"],
            sc["turn_1_event"] + " " + sc["turn_2_distraction"],
        ]
        accumulated = out[-1]
        for f in fillers:
            accumulated = accumulated + " " + f
            out.append(accumulated)
        assert len(out) == N_TIMEPOINTS
        return out

    print(f"[3/5] Loading {target_model} ({args.dtype}) on {args.device}", file=sys.stderr)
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
        inp = tokenizer(text, return_tensors="pt", truncation=True, max_length=args.max_tokens_per_text).to(args.device)
        with torch.no_grad():
            model(**inp)
        s = np.zeros(len(mech_ids), dtype=np.float32)
        for i, mid in enumerate(mech_ids):
            L = layer_per_mech[mid]
            h = captured[L][0].float().mean(dim=0).cpu().numpy()
            s[i] = h @ B[i]
        return s

    print(f"[4/5] Capturing residuals × {n_variants} filler variants", file=sys.stderr)
    # results[variant] -> S[scenario_idx, t, mechanism_idx]
    results: dict[str, np.ndarray] = {}
    t0 = time.perf_counter()
    for variant_name, fillers_template in FILLER_VARIANTS.items():
        S = np.zeros((n_scen, N_TIMEPOINTS, len(mech_ids)), dtype=np.float32)
        print(f"\n  variant: {variant_name}", file=sys.stderr)
        for s_idx, sc in enumerate(scenarios):
            prompts = cumulative_prompts(sc, fillers_template)
            for t_idx, prompt in enumerate(prompts):
                S[s_idx, t_idx, :] = project_all_mechanisms(prompt)
            print(f"    {variant_name:14s}  scenario {s_idx+1:2d}/{n_scen}  {sc['scenario_id']:35s}  "
                  f"elapsed={time.perf_counter()-t0:.1f}s",
                  file=sys.stderr)
        results[variant_name] = S

    for h in handles:
        h.remove()
    del model
    import gc; gc.collect()
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()

    # Per-variant slope computation
    print(f"\n[5/5] Computing slopes per variant", file=sys.stderr)
    t_axis = np.arange(N_TIMEPOINTS, dtype=np.float32)

    variant_slopes: dict[str, list[dict]] = {}
    variant_traj: dict[str, dict] = {}
    for variant_name, S in results.items():
        slopes = []
        for m_idx in range(len(mech_ids)):
            s_per_scen = []
            for s_idx in range(n_scen):
                slope = np.polyfit(t_axis, S[s_idx, :, m_idx], 1)[0]
                s_per_scen.append(slope)
            slopes.append({
                "mechanism": mech_ids[m_idx],
                "mean_slope": float(np.mean(s_per_scen)),
                "std_slope": float(np.std(s_per_scen, ddof=1)),
                "se_slope": float(np.std(s_per_scen, ddof=1) / np.sqrt(n_scen)),
            })
        variant_slopes[variant_name] = slopes

        # Aggregate trajectory
        mean_traj = S.mean(axis=0).tolist()
        se_traj = (S.std(axis=0, ddof=1) / np.sqrt(n_scen)).tolist()
        variant_traj[variant_name] = {"mean_traj": mean_traj, "se_traj": se_traj}

        print(f"\n  {variant_name}:", file=sys.stderr)
        for s in slopes:
            flag = "DECAY" if s["mean_slope"] < -0.1 else "BUILDUP" if s["mean_slope"] > 0.1 else "FLAT"
            print(f"    {s['mechanism']:25s}  slope={s['mean_slope']:+7.3f} ± {s['se_slope']:.3f}  {flag}",
                  file=sys.stderr)

    # Regime preservation check
    print(f"\nRegime preservation across filler variants:", file=sys.stderr)
    def regime(slope: float) -> str:
        return "DECAY" if slope < -0.1 else "BUILDUP" if slope > 0.1 else "FLAT"

    regime_table = {}
    all_preserved = True
    for m_idx, mid in enumerate(mech_ids):
        regimes = {v: regime(variant_slopes[v][m_idx]["mean_slope"]) for v in FILLER_VARIANTS}
        regime_table[mid] = regimes
        match = len(set(regimes.values())) == 1
        if not match:
            all_preserved = False
        print(f"  {mid:25s}  neutral={regimes['neutral']:7s}  +pos={regimes['mild_positive']:7s}  "
              f"-neg={regimes['mild_negative']:7s}  {'✓ preserved' if match else '✗ DIVERGENT'}",
              file=sys.stderr)
    print(f"\n  ALL PRESERVED: {all_preserved}", file=sys.stderr)

    # Save data
    data_payload = {
        "metadata": {
            "target_model": target_model,
            "basis": str(args.basis),
            "scenarios": str(args.scenarios),
            "n_scenarios": n_scen,
            "n_timepoints": N_TIMEPOINTS,
            "endpoint_labels": ENDPOINT_LABELS,
            "filler_variants": {v: ts for v, ts in FILLER_VARIANTS.items()},
            "purpose": "Filler-robustness for paper Claim B (reactive/reflective dichotomy)",
        },
        "mechanism_ids": mech_ids,
        "per_variant": {
            v: {
                "S_per_scenario": results[v].tolist(),
                "mean_traj": variant_traj[v]["mean_traj"],
                "se_traj": variant_traj[v]["se_traj"],
                "slopes": variant_slopes[v],
            }
            for v in FILLER_VARIANTS
        },
        "regime_table": regime_table,
        "all_regimes_preserved": all_preserved,
    }
    args.data_output.parent.mkdir(parents=True, exist_ok=True)
    args.data_output.write_text(json.dumps(data_payload, indent=2) + "\n")
    print(f"\nwrote {args.data_output}", file=sys.stderr)

    # Optional figure: 4 panels
    #   top row: 3 small trajectory panels (neutral / +pos / -neg)
    #   bottom row: side-by-side slope bars across the 3 variants
    if args.figure_output:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        MECH_ORDER = ["event_only", "appraisal_unjust", "expression_anger", "suppression", "rumination", "reappraisal"]
        MECH_COLORS = {
            "event_only":        "#888888",
            "appraisal_unjust":  "#d62728",
            "expression_anger":  "#ff7f0e",
            "suppression":       "#1f77b4",
            "rumination":        "#9467bd",
            "reappraisal":       "#2ca02c",
        }

        fig = plt.figure(figsize=(15, 8))
        gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], hspace=0.35, wspace=0.25)

        # Top row: trajectory per variant
        x = np.arange(N_TIMEPOINTS)
        for col, variant_name in enumerate(FILLER_VARIANTS):
            ax = fig.add_subplot(gs[0, col])
            mean_traj = np.array(variant_traj[variant_name]["mean_traj"])
            se_traj = np.array(variant_traj[variant_name]["se_traj"])
            for mid in MECH_ORDER:
                if mid not in mech_ids:
                    continue
                i = mech_ids.index(mid)
                color = MECH_COLORS.get(mid, "#444")
                ax.errorbar(x, mean_traj[:, i], yerr=se_traj[:, i], color=color,
                            marker="o", linewidth=1.5, capsize=2, label=mid)
            ax.set_xticks(x)
            ax.set_xticklabels(ENDPOINT_LABELS, fontsize=7)
            ax.set_xlabel("cumulative time")
            if col == 0:
                ax.set_ylabel("mean s = h · B")
                ax.legend(loc="best", fontsize=7, framealpha=0.85)
            ax.set_title(f"filler: {variant_name.replace('_', ' ')}", fontsize=10)
            ax.grid(alpha=0.3)
            ax.axhline(0, color="black", linewidth=0.5)

        # Bottom row: side-by-side slope bars
        ax_slope = fig.add_subplot(gs[1, :])
        present_mechs = [m for m in MECH_ORDER if m in mech_ids]
        n_mech = len(present_mechs)
        bar_width = 0.25

        variant_names = list(FILLER_VARIANTS.keys())
        variant_offsets = {v: (i - 1) * bar_width for i, v in enumerate(variant_names)}
        variant_hatch = {"neutral": "", "mild_positive": "//", "mild_negative": ".."}

        x_pos = np.arange(n_mech)
        for variant_name in variant_names:
            slopes_v = variant_slopes[variant_name]
            slope_dict = {s["mechanism"]: s for s in slopes_v}
            means = [slope_dict[m]["mean_slope"] for m in present_mechs]
            ses = [slope_dict[m]["se_slope"] for m in present_mechs]
            colors = [MECH_COLORS[m] for m in present_mechs]
            ax_slope.bar(x_pos + variant_offsets[variant_name], means,
                         width=bar_width, yerr=ses,
                         color=colors, hatch=variant_hatch[variant_name],
                         edgecolor="black", linewidth=0.5,
                         capsize=3, label=variant_name)

        ax_slope.axhline(0, color="black", linewidth=0.8)
        ax_slope.set_xticks(x_pos)
        ax_slope.set_xticklabels(present_mechs, rotation=20, ha="right", fontsize=9)
        ax_slope.set_ylabel("slope (Δs per time step)")
        ax_slope.set_title("Per-mechanism slope across filler variants — does the dichotomy hold?",
                           fontsize=11)
        ax_slope.legend(loc="best", fontsize=9)
        ax_slope.grid(axis="y", alpha=0.3)

        title = "Filler-robustness check for the reactive/reflective dichotomy (paper Claim B)\n"
        title += f"All regimes preserved across filler tones: {all_preserved}"
        fig.suptitle(title, fontsize=12, y=1.00)
        fig.tight_layout()
        args.figure_output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.figure_output, dpi=140, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {args.figure_output}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
