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

**Goal:** Generalize `affect_simulator` from 6 scalars (V/A/D + stress/frustration/
fatigue) to N-concept activations matching B, then wire the simulator to read
and write the LLM's residual stream during generation. Demonstrate emotional
state evolution across a 60-second driver scenario without prompt changes.

**Architecture sketch:**

1. **State migration.** Replace the 6-scalar AffectState with a vector of length
   N=15 (one entry per concept). Update appraisal rules (in `affect_simulator/
   src/appraisal.rs`) to map external events (cut-off, slow-traffic, yellow-light)
   to concept-level deltas instead of V/A/D nudges.
2. **Per-tick policy.** The simulator's existing `appraisal → state → policy`
   loop applies as-is, but `policy` now produces a 15-dim target vector
   `s_target` rather than a 3-dim α·V·{+,−} vector.
3. **Read path.** During each generation step, hook into the LLM's layer-24
   residual stream after the block, mean-pool over the last 8 tokens, and project
   to s = B @ h. Pass s into the simulator as the observation for this tick.
4. **Write path.** From simulator output `s_target`, compute injection direction
   `δ = B^T @ (s_target − s)`, and write `α · δ` back into the residual stream
   on the next forward pass (same layer or a later one — Phase 3 ablation).
5. **Demonstration scenario.** A 60-second driver monologue script with 5–10
   discrete events (slow traffic, cut-off, yellow light, polite merge, etc.).
   Show that the simulator's state evolves coherently — e.g., `equanimity` rises
   after a polite merge, `rage_profanity` activates after egregious cut-off,
   and the LLM's continuation in each window matches the simulator state without
   prompt changes mid-scenario.

**Acceptance criteria (proposed):**

- Simulator state matches LLM-residual state to within Pearson r ≥ 0.7 over the
  scenario (proves the read+write loop is stable, not drifting).
- Human-rated coherence: 80% of generated windows match the simulator-predicted
  affect state (3-rater Likert 1–5; mean ≥ 4).
- Injection magnitude `α` chosen such that the LLM remains coherent (no token
  collapse) — practically α ≤ 5 for 9B post-trained based on prior alpha-sweep
  work.

**Estimated effort:** 3 weeks. Major sub-tasks:

- Port npc-steering from MLX to PyTorch+CUDA (in npc-steering's deferred backlog
  per `npc-steering/notes/`). ~1 week.
- N-dim AffectState refactor in affect_simulator. ~1 week.
- Read/write wiring (forward hook + post-block injection). ~3 days.
- Scenario authoring + human eval. ~3 days.

**Risks:**

- α-stability: large injections cause token collapse (we saw this in the V/A/D
  alpha sweeps). Mitigation: limit `||α · δ||` to a fraction of `||h||`; clamp
  per-concept deltas.
- Feedback instability: read→state→write→read can oscillate or diverge.
  Mitigation: low-pass filter the simulator's `s_target` (already a feature of
  `affect_simulator`); use a small bias against rapid state changes.
- "Without prompting" is a binary criterion to a human reader. Defining "the
  prompt was unchanged" requires fixing the prompt at scenario start; mid-scenario
  injection is the only steering signal.

**Prerequisites:**

- Phase 1 basis (this plan) — REQUIRED.
- Phase 2 cross-modal — NOT required for the demo, but would let us drive the
  simulator from an audio stream instead of synthetic events.
- npc-steering PyTorch port — REQUIRED for residual hook + injection.
- affect_simulator's per-tick API exposed and tested — already done.

---

## Sub-plan creation criteria

Phase 2 becomes `plan-002-cross-modal-projection.md` when:

1. ADR-002 is accepted and B is stable.
2. We have decided on a cross-modal pairing dataset.
3. We have a downstream consumer that needs cross-modal projection (most likely
   Phase 3's "drive simulator from audio" extension).

Phase 3 becomes `plan-003-closed-loop-runtime.md` when:

1. ADR-002 is accepted.
2. npc-steering PyTorch port has started or completed.
3. affect_simulator's state migration to N-dim is scoped.

Until then, this appendix is the only Phase 2/3 design doc — additions go here,
not in separate files.
