# Plan-001 Appendix — Phase 2 and Phase 3 sub-plan stubs

> **Status:** Outlines only. Each becomes a full implementation plan
> (`plan-002-...md`, `plan-003-...md`) once Phase 1's basis (`adr-002`) is stable
> and a downstream consumer is identified.

These two phases together close the loop on the project's stated intent:
*"prove that text/audio/image input has affective effects on the model, and we
can maintain emotional state with a closed-loop system without needing to prompt"*.

---

## Phase 2 — Cross-modal projection validation

**Goal:** Show that audio and image inputs project onto the same concept basis B
that text inputs project onto. If high-arousal audio activates `rage_profanity`
+ `urgency_imperative` at similar magnitudes to high-arousal text, we have
empirical evidence for cross-modal affect representation.

**Architecture sketch:**

1. Pick eval set: ~30 audio clips with known V/A/D labels (MSP-Podcast subset
   from `data/msp_podcast/`), paired text descriptions, and (optionally) emotion-
   tagged images. Hold out from training.
2. Build text→residual encoder. Trivial: tokenize, forward through Qwen3.5-9B,
   capture layer-24 mean-pool.
3. Build audio→residual encoder. Use `matbee/whisper-to-vad`'s audio encoder as
   the front end, then a small bridge MLP (~2 layers, ~10K params) trained on a
   few thousand paired (audio, text) examples. Bridge maps whisper-encoder
   features → 4096-dim Qwen residual space.
4. Project both modalities onto B: `s_text = (B B^T)^-1 B h_text` and same for
   audio. Compare per-concept activations.
5. Report: cross-modal cosines per concept; correlation between
   `s_text(clip)` and `s_audio(clip)` over the eval set.

**Acceptance criteria (proposed):**

- Cross-modal cosine ≥ 0.5 for at least 8 of 15 concepts.
- Per-clip text↔audio correlation Pearson r ≥ 0.4.
- High-arousal audio (V<0, A>0.5) activates `rage_profanity` ∨ `urgency_imperative`
  ∨ `contempt_idiot` strongly (top-3) at least 70% of the time.

**Estimated effort:** 1.5 weeks (bridge training is the long pole; ~3 days for
plumbing + projection harness).

**Risks:**

- Bridge MLP may need much more paired data than Whisper's encoder offers.
  Fallback: linear bridge from whisper logits to B directly (skip residual space).
- Image modality requires picking an encoder (Qwen-VL? CLIP?). Defer until text+
  audio is solid.

**Prerequisites:**

- Phase 1 basis (this plan) shipped and reasonably stable.
- whisper-to-vad model accessible locally + understood (already integrated in
  `tools/affect_avatar_toolchain/`; reuse).
- A paired-modality dataset for bridge training (MSP-Podcast has audio +
  emotion labels; text descriptions need authoring or can be synthesized via
  Qwen).

---

## Phase 3 — Closed-loop runtime

> **Updated 2026-05-10 after Phase 1.7 + 1.8:** the original sketch below assumed a 15-concept *affect* basis with symmetric read+write across all dimensions. ADR-003 (2026-05-10) supersedes that with a more nuanced design grounded in Phase 1.6/1.7/1.8 evidence — the **mechanism basis** (6 dims) is the canonical write substrate; *only 3 of 6* mechanisms steer reliably; affect basis is read-only-supplementary; persona must be minimal. Updated design follows.

**Goal (unchanged):** Wire the simulator to read and write the LLM's residual stream during generation, demonstrating emotional state evolution across a multi-event scenario without mid-scenario prompt changes.

### Architecture (updated per ADR-003)

1. **State representation.** 6-dim mechanism state vector (s_mechanism) + optional 15-dim affect view (s_affect). Both produced by linear-probe projection at L24. Optional 3rd view: SAE shared-feature subset (e.g., feature 32519 = evaluation circuit; 61697 = intensity circuit) for two-view state representation per findings-010.

2. **Per-tick policy.** Simulator's `appraisal → state → policy` loop produces:
   - **Targets for steerable mechanisms only**: `α_suppression`, `α_appraisal_unjust`, `α_anger` ∈ [0, 5]
   - **Read-only state observations**: `s_rumination`, `s_reappraisal`, `s_event_only` flow into appraisal rules but are NOT injected back. E.g., "if s_rumination > threshold, increase α_suppression next tick" or "if s_reappraisal rising, taper all αs."

3. **Read path.** Each generation step (or every N tokens, configurable):
   - Forward through the model with the current α-weighted residual injection active
   - Hook L24 residual after the block, mean-pool over the last 8–16 tokens (config tradeoff: shorter window = more reactive, longer = more stable)
   - Project: `s_mech = h · B_mechanism` (6-dim) and optionally `s_affect = h · B_affect` (15-dim)
   - Pass into simulator as observations

4. **Write path.** From simulator output:
   - `δ = α_suppression · B[suppression] + α_appraisal · B[appraisal_unjust] + α_anger · B[expression_anger]`
   - **Per-mechanism α calibration to overcome dominance hierarchy** (per findings-008): suppression dominates appraisal & anger; anger dominates appraisal. Recommended starting α weights: `α_suppression=3, α_anger=4, α_appraisal=5` (weakest gets highest α).
   - α-budget cap: per-mechanism ≤ 5; ‖δ‖ sum-magnitude ≤ 12. This stays in the safe regime where Phase 1.8 Task B saw no collapse.
   - Inject post-block at L24 each forward pass.

5. **Generation regime.**
   - **Minimal persona prompt** (per findings-006). Heavy personas (calm_commuter-style) dominate steering; this is the Phase 1.6 wall. Use: *"You are continuing this person's internal monologue. Respond in 1-3 sentences as that person would think — first person, present tense, brief."*
   - **Affectively rich event prompts** (per findings-008). Probe-content matters; bare "What happens next?" prompts default to single-mechanism response. Closed-loop scenarios should provide enough situational complexity that multi-mechanism response space is admitted.

6. **Demonstration scenario.** A 60-second driver-monologue script (or social/workplace-monologue — both domains validated in findings-009) with 5–10 discrete events. Show that mechanism state evolves coherently across events — e.g., a cut-off elevates `s_anger` and `s_appraisal_unjust`; a calm interlude tapers them; a sympathetic empathy moment elevates none of the steerables but is observable in the persistence pattern (rumination after the event survives the calm interlude). LLM continuation in each window matches simulator-predicted mechanism state.

### Acceptance criteria (revised)

- **State stability**: simulator-predicted mechanism state matches LLM-residual mechanism state at Pearson r ≥ 0.7 over the scenario (read+write loop doesn't drift).
- **Steering reliability**: 70% of windows where simulator targets a steerable mechanism produce the predicted mechanism shift in the LLM's continuation. (Note: 70% is below Phase 1.8 Task B's 100% per-pair pass rate but above its ~20% per-probe rate. The closed-loop will run on richer probes than Task B's single-event minimal probes, so we expect intermediate reliability.)
- **Persistence-correctness**: rumination R_reactivation positive (p<0.05) when the simulator schedules narrative resumption after distraction. Validates that the read path correctly picks up persistence dynamics.
- **No token collapse**: greedy decoding remains coherent throughout. α-budget cap is the safety mechanism.
- **Persona-stability**: minimal persona is preserved across the scenario (no degradation in first-person internal-monologue style).

### Estimated effort (revised)

~2.5 weeks (down from 3 weeks — Phase 1.7+1.8 unblocked several questions):

- ~~Port npc-steering from MLX to PyTorch+CUDA~~ — Phase 1's spike scripts (`spike_e5`, `04b`, `04c`, `04d`) already provide PyTorch hook + injection. Reuse pattern. ~3 days for runtime wrapper.
- ~~N-dim AffectState refactor~~ — Affect simulator's appraisal rules need rewriting around the 6-mechanism state, not symmetric N-dim. ~5 days.
- Read/write wiring (forward hook + post-block injection) — ~2 days.
- Per-mechanism α calibration ablation — ~2 days.
- Scenario authoring + human eval — ~3 days.

### Risks (revised)

- **Dominance hierarchy cascading**: Phase 1.8 Task B tested 2-way compositional injection. 3-way and 4-way may show worse hierarchy effects (suppression overwhelming everything). Mitigation: empirical α calibration per scenario, with bias adjustments per finding-008.
- **Read-only mechanisms can't drive the loop**: rumination and reappraisal are observable but not directly writable. The loop's response to them is *indirect* (through appraisal-rule updates of writable αs). If the scenario has emotional content that calls for rumination/reappraisal mid-loop, the simulator can't directly set those — only respond to them. Cleaner architecture, but requires careful appraisal-rule design.
- **α-stability**: Phase 1.6 saw collapse at affect-direction α=16. Phase 1.8 Task B saw no collapse at mechanism joint α=5,5. The mechanism basis has more headroom than the affect basis but isn't unlimited. Cap enforcement is the mitigation.
- **Feedback instability**: read→state→write→read could oscillate. Mitigation: low-pass filter (simulator already has this); per-step α changes capped at ±1.0 from previous step.
- **"Without prompting" interpretation**: scenario-start prompt is fixed; per-tick injection is the only steering signal. Demonstrate the persona is unchanged from start to end of scenario as the binary "no mid-scenario prompting" check.

### Prerequisites

- Phase 1.7 + 1.8 mechanism basis (this plan + plan-002 + plan-003) — DONE, ADR-003 establishes canonical artifacts.
- Phase 2 cross-modal — NOT required for demo (event sequence can be synthetic). Would enable Phase 3.5: drive the simulator from audio.
- ~~npc-steering PyTorch port~~ — covered by Phase 1's spike scripts.
- affect_simulator per-tick API — already done.

---

## Sub-plan creation criteria

> **Note:** plan-002 in this directory is the appraisal mechanism plan (Phase 1.7), NOT the Phase 2 cross-modal plan. Phase 2 sub-plan, when authored, will be `plan-005-cross-modal-projection.md` (since plan-003 is Phase 1.8 followups and plan-004 will be Phase 3 closed-loop runtime per ADR-003 close-out).

Phase 2 becomes `plan-005-cross-modal-projection.md` when:

1. ADR-002 is accepted and B is stable.
2. We have decided on a cross-modal pairing dataset.
3. We have a downstream consumer that needs cross-modal projection (most likely
   Phase 3's "drive simulator from audio" extension).

Phase 3 becomes `plan-004-closed-loop-runtime.md` when:

1. ADR-003 is accepted (DONE 2026-05-10).
2. ~~npc-steering PyTorch port has started or completed~~ — covered by Phase 1's spike scripts.
3. affect_simulator's state migration is scoped per ADR-003's design recommendations.

The Phase 3 design notes above (updated 2026-05-10) supersede the original sketch and are sufficient
to draft `plan-004-closed-loop-runtime.md` whenever the work begins. ADR-003 §"Phase 3 design recommendation"
is the canonical reference for that future plan.
