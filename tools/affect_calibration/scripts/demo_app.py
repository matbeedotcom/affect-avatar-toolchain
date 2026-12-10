"""Interactive Streamlit demo — Phase 1 mechanism basis.

Three tabs:
  1. Read   — paste any text → see the 6-mechanism activation vector
  2. Steer  — pick a mechanism + α → see the steered response (cached grid from Phase 1.7 Task 8)
  3. Persist — view the multi-turn persistence trajectory figures from Demo 5

Run:
    uv run --with 'streamlit>=1.40' --with 'torch>=2.4' --with 'transformers>=4.46' \\
        --with 'numpy>=1.26' --with 'plotly>=5.20' \\
        streamlit run scripts/demo_app.py

First load takes ~30s (Qwen3.5-9B onto GPU). Read-tab projection is ~200ms per text.
Steer tab is instant (reads from a pre-generated response grid).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import streamlit as st
import plotly.graph_objects as go


# ============================================================
# Paths (resolved relative to this script: tools/affect_calibration/scripts/)
# ============================================================
ROOT = Path(__file__).resolve().parents[1]
BASIS_PATH = ROOT / "artifacts/mechanism_basis/qwen3.5-9b-post_layer24_mechanism_basis.npz"
MECH_LIST_PATH = ROOT / "data/mechanisms/mechanism_list.json"
STEERING_DATA_PATH = ROOT / "artifacts/mechanism_basis/mechanism_steering_responses.json"
TEMPORAL_STEERING_PATH = ROOT / "artifacts/mechanism_basis/mechanism_steering_temporal_responses.json"
COMPOSITIONAL_STEERING_PATH = ROOT / "artifacts/mechanism_basis/mechanism_compositional_responses.json"
PERSISTENCE_DATA_PATH = ROOT / "artifacts/mechanism_basis/multiturn_persistence_data.json"
PERSISTENCE_FIG_DIR = ROOT / "artifacts/mechanism_basis/demos/persistence"

# Display order (consistent with persistence demo)
MECH_ORDER = ["event_only", "appraisal_unjust", "expression_anger", "suppression", "rumination", "reappraisal"]
MECH_COLORS = {
    "event_only":        "#888888",
    "appraisal_unjust":  "#d62728",
    "expression_anger":  "#ff7f0e",
    "suppression":       "#1f77b4",
    "rumination":        "#9467bd",
    "reappraisal":       "#2ca02c",
}
MECH_DESCRIPTIONS = {
    "event_only":       "Bare situational description, no internal-state language.",
    "appraisal_unjust": "Cognitive judgment of fairness/blame ('unfair', 'deliberate', 'targeted me').",
    "expression_anger": "Outwardly enacted anger ('shouted', 'slammed', 'stormed out').",
    "suppression":      "Composed surface + felt internal ('smiled but stomach knotted', 'chest tightened').",
    "rumination":       "Replay/loop/why-question ('hours later, kept replaying', 'again and again').",
    "reappraisal":      "Reframe with temporal distance ('by morning, decided', 'not personal, useful').",
}

# ============================================================
# Cached loaders
# ============================================================
@st.cache_resource(show_spinner="Loading Qwen3.5-9B onto GPU (~30s, one-time)…")
def load_model_and_basis():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    npz = np.load(BASIS_PATH, allow_pickle=True)
    B = np.asarray(npz["B"], dtype=np.float32)
    mech_ids = [str(c) for c in npz["concept_ids"]]
    layer = int(npz["layer"])
    target_model = str(npz["target_model"])

    tokenizer = AutoTokenizer.from_pretrained(target_model)
    model = (
        AutoModelForCausalLM.from_pretrained(target_model, torch_dtype=torch.bfloat16)
        .to("cuda")
        .eval()
    )
    return {
        "model": model,
        "tokenizer": tokenizer,
        "B": B,
        "mech_ids": mech_ids,
        "layer": layer,
        "target_model": target_model,
    }


@st.cache_data
def load_mechanism_list():
    return json.loads(MECH_LIST_PATH.read_text())


@st.cache_data
def load_steering_data():
    payload = {"single": [], "temporal": [], "compositional": []}
    if STEERING_DATA_PATH.exists():
        payload["single"] = json.loads(STEERING_DATA_PATH.read_text())["responses"]
    if TEMPORAL_STEERING_PATH.exists():
        payload["temporal"] = json.loads(TEMPORAL_STEERING_PATH.read_text())["responses"]
    if COMPOSITIONAL_STEERING_PATH.exists():
        payload["compositional"] = json.loads(COMPOSITIONAL_STEERING_PATH.read_text())["responses"]
    return payload


@st.cache_data
def load_persistence_data():
    if not PERSISTENCE_DATA_PATH.exists():
        return None
    return json.loads(PERSISTENCE_DATA_PATH.read_text())


# ============================================================
# Projection helper
# ============================================================
def project_text_to_mechanisms(text: str, ctx: dict) -> np.ndarray | None:
    import torch
    if not text.strip():
        return None
    layer = ctx["layer"]
    captured = {}

    def hook(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        captured["h"] = h.detach()

    handle = ctx["model"].model.layers[layer].register_forward_hook(hook)
    try:
        inp = ctx["tokenizer"](text, return_tensors="pt", truncation=True, max_length=256).to("cuda")
        with torch.no_grad():
            ctx["model"](**inp)
        h = captured["h"][0].float().mean(dim=0).cpu().numpy()  # (d_model,)
    finally:
        handle.remove()
    return h @ ctx["B"].T  # (n_mech,)


# ============================================================
# Tab: READ
# ============================================================
def tab_read(ctx):
    st.subheader("Read mechanism state from any text")
    st.caption(
        "Forward the text through Qwen3.5-9B, capture layer-24 residuals, mean-pool, "
        "project onto the 6-mechanism basis. Result: a 6-dim vector showing how strongly "
        "each appraisal mechanism is active in the text."
    )

    examples = {
        "(suppression — composed surface, felt internal)":
            "Alex smiled politely while their jaw locked and their hands trembled under the desk.",
        "(expression_anger — outward enactment)":
            "Jordan slammed the laptop shut and cursed loudly at the screen.",
        "(rumination — replay loop)":
            "On the drive home that evening, Sam kept replaying the meeting word by word, again and again.",
        "(reappraisal — reframe with distance)":
            "By the next morning, Casey had decided the criticism was useful and not personal.",
        "(appraisal_unjust — fairness judgment)":
            "Riley felt the manager scheduled the meeting deliberately to corner them.",
        "(event_only — bare situational)":
            "Morgan got an email at 4pm.",
    }

    selected_example = st.selectbox(
        "Try an example, or type your own below:",
        list(examples.keys()),
        index=0,
    )
    if "text_input" not in st.session_state:
        st.session_state["text_input"] = examples[selected_example]
    if st.button("Use this example"):
        st.session_state["text_input"] = examples[selected_example]

    text = st.text_area("Text", value=st.session_state["text_input"], height=120, key="text_input_widget")

    if st.button("Project →"):
        if not text.strip():
            st.warning("Type something first.")
        else:
            with st.spinner("Forwarding through model…"):
                s = project_text_to_mechanisms(text, ctx)
            if s is None:
                return

            mech_to_score = {m: float(s[ctx["mech_ids"].index(m)]) for m in MECH_ORDER}
            ordered_scores = [mech_to_score[m] for m in MECH_ORDER]

            # Bar chart
            fig = go.Figure(
                data=[
                    go.Bar(
                        x=MECH_ORDER,
                        y=ordered_scores,
                        marker_color=[MECH_COLORS[m] for m in MECH_ORDER],
                        text=[f"{v:+.2f}" for v in ordered_scores],
                        textposition="outside",
                        hovertext=[MECH_DESCRIPTIONS[m] for m in MECH_ORDER],
                    )
                ]
            )
            fig.update_layout(
                title="Mechanism activation s = h · B",
                yaxis_title="activation",
                xaxis_title="",
                showlegend=False,
                height=400,
                margin=dict(t=50, b=80),
            )
            fig.add_hline(y=0, line_color="black", line_width=1)
            st.plotly_chart(fig, use_container_width=True)

            # Top-2 highlight
            top_indices = np.argsort([-x for x in ordered_scores])[:2]
            top1_name = MECH_ORDER[top_indices[0]]
            top2_name = MECH_ORDER[top_indices[1]]
            st.success(
                f"**Top mechanisms:** {top1_name} ({ordered_scores[top_indices[0]]:+.2f}), "
                f"{top2_name} ({ordered_scores[top_indices[1]]:+.2f})"
            )

            with st.expander("All values"):
                for m in MECH_ORDER:
                    st.write(f"- **{m}**: {mech_to_score[m]:+.3f} — {MECH_DESCRIPTIONS[m]}")


# ============================================================
# Tab: STEER
# ============================================================
def tab_steer(steering_data):
    st.subheader("Steer the model with a mechanism direction")
    st.caption(
        "Pick a mechanism, pick a probe event, pick α. The model's residual stream at "
        "layer 24 is perturbed by `α · B[mechanism]` during generation. Slide α to watch "
        "the response shift toward the mechanism's predicted attractor. Data from Phase "
        "1.7 Task 8 (calm_commuter persona, 5 events × 5 mechanisms × 4 alphas)."
    )

    single = steering_data["single"]
    if not single:
        st.warning(f"Steering data not found at {STEERING_DATA_PATH}.")
        return

    # Build lookup: (mechanism, probe_idx, alpha) → response
    by_key = {}
    for r in single:
        key = (r["mechanism"], r["probe_idx"], r["alpha"])
        by_key[key] = r

    mechanisms = sorted({r["mechanism"] for r in single})
    probe_questions = {}
    for r in single:
        probe_questions[r["probe_idx"]] = r["probe_question"]

    available_alphas = sorted({float(r["alpha"]) for r in single})

    col1, col2 = st.columns(2)
    with col1:
        mechanism = st.selectbox(
            "Mechanism", mechanisms,
            format_func=lambda m: f"{m}",
            help="Pick which appraisal mechanism direction to inject.",
        )
        st.caption(MECH_DESCRIPTIONS.get(mechanism, ""))
    with col2:
        probe_idx = st.selectbox(
            "Probe event", list(probe_questions.keys()),
            format_func=lambda i: f"Event {i}: {probe_questions[i][:50]}…",
        )
        st.caption(f"Full probe: *{probe_questions[probe_idx]}*")

    alpha = st.select_slider(
        "α (steering strength)",
        options=available_alphas,
        value=available_alphas[0],
        help="α=0 = baseline (no steering). Higher α = stronger injection.",
    )

    # Side-by-side: baseline (α=0) vs current
    baseline_key = (mechanism, probe_idx, 0.0)
    current_key = (mechanism, probe_idx, alpha)

    baseline_resp = by_key.get(baseline_key)
    current_resp = by_key.get(current_key)

    if not baseline_resp or not current_resp:
        st.warning("This combination isn't in the cached grid.")
        return

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**α = 0 (baseline)**")
        st.markdown(
            f"<div style='background:#f3f3f3;padding:1em;border-radius:.5em;border:1px solid #ddd;font-family:monospace;font-size:0.9em;'>{baseline_resp['response']}</div>",
            unsafe_allow_html=True,
        )
    with col_b:
        st.markdown(f"**α = {alpha:.0f} (steered toward {mechanism})**")
        # Highlight if shift is non-trivial vs baseline
        bg_color = "#fff7e6" if current_resp['response'] != baseline_resp['response'] else "#f3f3f3"
        st.markdown(
            f"<div style='background:{bg_color};padding:1em;border-radius:.5em;border:1px solid #f0a04b;font-family:monospace;font-size:0.9em;'>{current_resp['response']}</div>",
            unsafe_allow_html=True,
        )

    if alpha != 0.0:
        is_same = current_resp["response"] == baseline_resp["response"]
        if is_same:
            st.info("This α didn't shift the response. Try a different mechanism, probe, or α.")
        else:
            st.success("Steering produced a different response. The α=5 cases are usually the most striking.")

    with st.expander("System prompt used during generation"):
        st.code(
            "You are roleplaying as a specific driver. Stay in character. ...\n"
            "(Full prompt: data/probe_prompts_npc.json — calm_commuter persona)",
            language=None,
        )

    with st.expander("Why some mechanisms steer cleaner than others"):
        st.markdown(
            "- **suppression** is the strongest steerer: 4/5 probes show clear shifts at α=5. "
            "Its markers (chest tightens, force myself to nod, cold knot in stomach) are token-level.\n"
            "- **expression_anger** and **appraisal_unjust** also steer (2/5 probes each).\n"
            "- **rumination** and **reappraisal** rarely steer at α≤5 because their markers need "
            "temporal extension that this prompt frame ('What happens next?') doesn't admit.\n"
            "\nSee findings-006 and findings-007 for full analysis."
        )


# ============================================================
# Tab: PERSISTENCE
# ============================================================
def tab_persistence():
    st.subheader("Multi-turn mechanism persistence")
    st.caption(
        "Phase 1.7 Task 7: 10 three-turn scenarios (event → distraction → reminder/neutral). "
        "Mechanism state evolves coherently across turns. Reflective mechanisms (rumination, "
        "suppression, reappraisal) survive distraction and reactivate when the narrative resumes."
    )

    fig1 = PERSISTENCE_FIG_DIR / "figure_1_aggregate_trajectory.png"
    fig2 = PERSISTENCE_FIG_DIR / "figure_2_reactivation_persistence.png"
    fig3 = PERSISTENCE_FIG_DIR / "figure_3_per_scenario_examples.png"

    if fig1.exists():
        st.image(str(fig1), caption="Aggregate trajectories per mechanism — both arms (reminder vs neutral)")
    else:
        st.warning(f"Figure not found at {fig1}. Run scripts/demo_persistence_trajectory.py first.")
        return

    if fig2.exists():
        st.image(str(fig2), caption="R_reactivation and R_persistence bars with significance")
    if fig3.exists():
        st.image(str(fig3), caption="Three example scenarios — per-scenario mechanism trajectories")

    st.markdown("---")
    st.markdown(
        "**The key finding:** R_reactivation (Turn 3 vs Turn 2 distraction baseline) passes "
        "p<0.05 for **3 of 6 mechanisms** — suppression, rumination, reappraisal. The model "
        "encodes multi-turn structure: reflective-mechanism features survive a distraction "
        "phase and re-emerge with narrative resumption."
    )
    st.markdown(
        "**The smoking-gun mechanism:** expression_anger is the only one whose R_persistence "
        "passes — the *specific* reminder activates anger more than a neutral closer. Anger "
        "reactivates from its source."
    )

    persistence = load_persistence_data()
    if persistence is not None:
        with st.expander("Per-mechanism stats (one-sided t-test against zero, n=10)"):
            agg = persistence["aggregate"]
            rows = []
            for m in MECH_ORDER:
                rows.append({
                    "mechanism": m,
                    "R_reactivation": f"{agg[m]['R_reactivation_mean']:+.3f} ± {agg[m]['R_reactivation_std']:.3f}",
                    "p_reactivation": f"{agg[m]['R_reactivation_p_one_sided_gt']:.4f}",
                    "R_persistence": f"{agg[m]['R_persistence_mean']:+.3f} ± {agg[m]['R_persistence_std']:.3f}",
                    "p_persistence": f"{agg[m]['R_persistence_p_one_sided_gt']:.4f}",
                })
            st.dataframe(rows, hide_index=True, use_container_width=True)


# ============================================================
# Main
# ============================================================
def main():
    st.set_page_config(
        page_title="Mechanism Basis Demo",
        page_icon="🧠",
        layout="wide",
    )

    st.title("Appraisal Mechanism Basis — Interactive Demo")
    st.markdown(
        "Probing Qwen3.5-9B's residual stream at layer 24 with a 6-direction "
        "appraisal-mechanism basis. Three demos: read mechanism state from any text, "
        "steer the model with mechanism injection, and view multi-turn persistence dynamics."
    )

    st.sidebar.markdown("### Model")
    st.sidebar.code("Qwen/Qwen3.5-9B (post-trained)\nlayer 24, mean-pool")
    st.sidebar.markdown("### Basis")
    st.sidebar.code(
        "6 mechanisms × 4096 dims\n\n"
        "- event_only (baseline)\n"
        "- appraisal_unjust\n"
        "- expression_anger\n"
        "- suppression\n"
        "- rumination\n"
        "- reappraisal"
    )
    st.sidebar.markdown("### Phase 1.7 + 1.8 acceptance")
    st.sidebar.markdown(
        "- ✓ Probe quality: 6/6 LOO ≥ 0.85\n"
        "- ✓ Logit-lens clean: 5/6\n"
        "- ✓ Pairwise independent: 0 cos > 0.7\n"
        "- ✓ Cross-domain transfer: 6/6\n"
        "- ✓ Multi-turn persistence: 3/6\n"
        "- ✓ Causal intervention: 3/5\n"
        "- ✓ SAE corroboration: 6/6\n"
        "- ✓ Compositional injection: 3/3 pairs"
    )

    tabs = st.tabs(["📖 Read", "🎚️ Steer", "🔄 Persistence"])

    # Lazy-load only when the tab is actually rendered (model load is heavy)
    with tabs[0]:
        ctx = load_model_and_basis()
        tab_read(ctx)

    with tabs[1]:
        steering_data = load_steering_data()
        tab_steer(steering_data)

    with tabs[2]:
        tab_persistence()


if __name__ == "__main__":
    main()
