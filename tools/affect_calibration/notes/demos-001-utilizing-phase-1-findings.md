# Demos: utilizing the Phase 1 findings

> **Status:** Demo portfolio for review. Each demo stands alone; we can build any subset.
> **Date:** 2026-05-10
> **Scope:** Demonstrations only — no productization, no papers, no closed-loop runtime.

## What "demonstration" means here

Each demo is a **self-contained artifact** that makes one Phase 1 finding visible:
- Either a runnable script with a reproducible transcript, OR
- A static gallery (markdown/HTML) curated from generated outputs, OR
- A small interactive UI (Streamlit / Gradio) that lets you poke at the basis live

No new research questions, no new corpus authoring, no new architecture decisions. Each demo *uses* what we already validated.

---

## Quick wins (≤1 day each — leverage existing data and harnesses)

### Demo 1: Mechanism reader — "read the mind of any text"
**Pitch:** Paste any text → see its 6-mechanism activation vector. Bar chart of suppression / appraisal_unjust / expression_anger / rumination / reappraisal / event_only.

**Demonstrates:** Read-side validation. The basis projects meaningful signal from any input.

**Mechanism:** Streamlit (or Gradio) app wrapping the L24 mean-pool + B@h projection. Tokenizer + model + basis npz already cached.

**Effort:** ~4 hours.

**Visual:** Live-updating bar chart per text input. Could overlay reference distributions (e.g., "where this text scores relative to the mechanism corpus mean").

### Demo 2: Affect-vs-mechanism A/B card
**Pitch:** Side-by-side: same probe, same α, steered with the **affect basis** direction (Phase 1.6) vs steered with the **mechanism basis** direction (Phase 1.7+1.8). Shows the persona-dominance wall directly.

**Demonstrates:** The read-write asymmetry. The single most surprising Phase 1 finding.

**Mechanism:** Curate ~5 examples by reading the existing `concept_steering_responses.json` (Phase 1.6) and `mechanism_steering_responses.json` (Phase 1.7) — pair them on matching probes/events, present as side-by-side cards.

**Effort:** ~3 hours (pure curation, no new generation needed).

**Visual:** Markdown gallery with paired text blocks.

### Demo 3: Compositional steering showcase
**Pitch:** ~10 hand-picked compositional outputs from Phase 1.8 Task B. The "anger is hot and sharp, but underneath it, a cold dread settles in my chest" example is the marquee.

**Demonstrates:** Compositional injection works. Multi-mechanism response space.

**Mechanism:** Curate from `mechanism_compositional_responses.json` — annotate each with which markers came from which mechanism.

**Effort:** ~3 hours.

**Visual:** Annotated text cards with mechanism markers highlighted.

### Demo 4: Cross-domain transfer visual
**Pitch:** ROC curves and discriminability histograms for all 6 mechanisms on the driving-domain holdout. Shows AUC = 1.000 visually.

**Demonstrates:** Tier 2 cross-domain transfer. Mechanisms generalize across content domains.

**Mechanism:** Pure plotting from `mechanism_tier2_results.json`. No new compute.

**Effort:** ~2 hours.

**Visual:** Six per-mechanism subplots: histogram of s-scores for positives vs negatives, with ROC AUC.

### Demo 5: Multi-turn persistence trajectory
**Pitch:** Replay a 3-turn scenario (event → distraction → reminder), show the 6-mechanism state evolving turn-by-turn, with `rumination` reactivation visible.

**Demonstrates:** Tier 3 R_reactivation finding. The model's mechanism features survive distraction.

**Mechanism:** Pure plotting from `multiturn_persistence_data.json`. Pick the 2-3 cleanest scenarios. Could be one figure per scenario.

**Effort:** ~3 hours.

**Visual:** Six-line time-series chart per scenario (one line per mechanism, time = turn). Annotate the reactivation moments.

---

## Medium effort (1-3 days each — small new wiring)

### Demo 6: "Affect dial" — single-mechanism steering slider
**Pitch:** Streamlit app: pick a mechanism, pick a probe, slide α from 0 to 5, response updates. Shows steering working live.

**Demonstrates:** Causal intervention works (Tier 4).

**Mechanism:** Streamlit + Qwen3.5-9B + injection hook. To make it snappy, can pre-compute a grid (5 mechanisms × 5 probes × 6 alphas = 150 cached responses) so slider is instant.

**Effort:** 1-1.5 days.

**Visual:** Slider + response text + small mechanism-vector chart showing the read-back state.

### Demo 7: SAE shared-circuit explorer
**Pitch:** Paste any text → see top-10 SAE features that fire on its L24 residual → highlight which mechanism each feature is associated with. Shared circuits (32519, 61697) flagged.

**Demonstrates:** SAE corroboration + feature-bundle structure.

**Mechanism:** Streamlit + Qwen + SAE encoder + the `sae_mechanism_features.json` lookup table.

**Effort:** 1-1.5 days.

**Visual:** Top-10 features as a sortable table with cosines and which-mechanisms columns.

### Demo 8: Live commentary — mechanism trajectory over a long passage
**Pitch:** Feed a 500-1000 word emotional narrative; compute mechanism state with a sliding window (every ~20 tokens); plot the trajectory under the text. Watch how rumination, suppression, expression_anger rise and fall as the story unfolds.

**Demonstrates:** The basis as a *dynamic* read tool over continuous text.

**Mechanism:** Custom script: tokenize, sliding window, capture L24 mean-pool per window, project to B, plot trajectory.

**Effort:** 1-1.5 days. Could use a short story or a personal-essay text as the demo content.

**Visual:** Text in a pane on left, synchronized line chart of 6 mechanisms over position on right. Hovering on a chart point highlights the corresponding text span.

---

## Bigger demo (3-7 days)

### Demo 9: Mini scenario player — "no-prompting" demo
**Pitch:** Single 5-7 event driver-monologue scenario. Simulator authored manually (no Rust integration); decides which mechanisms to inject after each event based on hand-coded appraisal rules. Generates continuation with mechanism injection at each event. Output: a transcript + a state trajectory plot.

**Demonstrates:** "Maintain emotional state without mid-scenario prompting" — the project's foundational claim.

**Mechanism:** Python script + minimal hand-coded rules + the existing injection harness.

**Effort:** 3-5 days. (Same as **C1** in options-001; this is the "demo-grade" version, much simpler than full Phase 3.)

**Visual:** Scenario transcript with mechanism-state visualization at each event boundary.

### Demo 10: Avatar-coupled mini-scene
**Pitch:** Demo 9 + map mechanism state → V/A/D → blendshapes via the affect_avatar_toolchain. Render an animated avatar reacting to events. ~30-60 second demo video.

**Demonstrates:** End-to-end "language model state → emotional state → facial animation" pipeline.

**Mechanism:** Demo 9 + mechanism→VAD mapping (hand-authored or learned) + existing avatar pipeline.

**Effort:** 5-7 days. Mostly the mechanism→VAD bridge and the avatar rendering integration.

**Visual:** Recorded video.

---

## Recommended starter pack

If you want a **4-demo portfolio** that covers the breadth of Phase 1's findings with minimal effort, I'd suggest:

| # | demo | effort | covers |
|---|---|---|---|
| **2** | Affect-vs-mechanism A/B card | 3 h | The Phase 1.6 wall + Phase 1.7 unlock |
| **3** | Compositional steering showcase | 3 h | Tier 4 + compositional finding |
| **4** | Cross-domain transfer visual | 2 h | Tier 2 generalization |
| **5** | Multi-turn persistence trajectory | 3 h | Tier 3 dynamics |

**Total: ~11 hours = ~1.5 days.** All four are pure curation/plotting from existing artifacts. No new compute, no new model loads, no UX iteration. Output is markdown + figures, fits in a single results subfolder.

These four together tell a complete story of the project's findings to anyone who looks at them.

If you want **one interactive piece** as a centerpiece for sharing or live demos, add:

| # | demo | effort | role |
|---|---|---|---|
| **6** | "Affect dial" Streamlit | 1-1.5 d | Live interaction; people poke at it themselves |

That brings the portfolio to ~3 days total — a credible "deliverable" by end of week.

If you want the **most ambitious single demo**, it's:

| # | demo | effort | role |
|---|---|---|---|
| **9** | Mini scenario player | 3-5 d | Demonstrates "no prompting" claim end-to-end |

This is the only demo that touches the full Phase 3 ambition while being demo-scoped (not runtime-scoped).

---

## Decision points

1. **Pure-curation portfolio (demos 2, 3, 4, 5)** — ~1.5 days, four artifacts, covers all Phase 1 findings statically.
2. **Curation + one interactive (demos 2-5 + 6)** — ~3 days, adds live-interaction surface.
3. **One big demo (demo 9)** — ~5 days, deeper but narrower.
4. **Avatar-integration finale (demo 10)** — ~7 days, connects to the broader toolchain.
5. **Anything else missing** from the demo set?

Pick a subset and I'll start building.
