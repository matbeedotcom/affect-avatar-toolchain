# Phase 1.8 — Mechanism Steering Followups

> **Status:** Draft — for review before execution.
> **Date:** 2026-05-10
> **Supersedes:** the "open work" sections of plan-002 (Tasks 6 and 9 carry forward; Tier 2 was unscheduled in plan-002, lands here).

**Goal:** Close out Phase 1.7 by answering five remaining questions, four of which emerged from findings-006 (causal intervention) and one of which was deferred from plan-002. Each task is independently testable and binary in outcome (PASS/FAIL or hypothesis-confirmed/refuted). Total estimated work: ~10–12 hours.

**Why now:** Phase 1.7 already established 5 of 7 tier-acceptance criteria for the mechanism basis (probe quality, logit-lens semantic coherence, pairwise independence, multi-turn persistence reactivation, causal intervention). Findings-006 surfaced two specific architectural questions (does framing matter? does compositional injection compose?) whose answers determine whether Phase 3's closed-loop runtime can be built on the mechanism basis as currently designed, or needs additional engineering. Phase 1.8 answers those architectural questions before we commit Phase 3 design.

**Tech stack:** Same as Phase 1.7 (Python 3.11+, PyTorch + transformers, sklearn, numpy, uv). All needed scripts exist and only need argparse-level edits or new probe data.

---

## Where we are (Phase 1.7 result summary)

| tier | criterion | result |
|---|---|---|
| 1 | probe LOO ≥ 0.85 (≥4/6) | **PASS** (6/6) |
| 1 | probe holdout ≥ 0.75 (≥4/6) | **PASS** (5/6) |
| 1b | logit-lens semantic coherence (≥4/6 clean) | **PASS** (5/6 clean, 1/6 mixed) |
| — | pairwise cos > 0.7 (≤2 pairs) | **PASS** (0) |
| 3 | rumination R_persistence > 0 (literal) | **FAIL** |
| 3 | persistence detectable substantively | **PASS** via R_reactivation, 3/6 mechanisms p<0.05 |
| 4 | causal intervention: ≥1 mechanism shifts at α≤5 | **PASS** (3/5: suppression, appraisal_unjust, expression_anger) |

**Remaining open:** Tier 1b SAE-feature corroboration; Tier 2 cross-domain transfer; ADR-003 final writeup. Plus two new questions from findings-006: probe-framing dependence, and compositional-injection viability.

---

## Tasks

### Task A — Temporal-extension probes (rumination, reappraisal write-side)

**Question:** Findings-006 showed `rumination` (mean shift score 0.4) and `reappraisal` (0.2) steered weakly under "What happens next?" prompts, while `suppression`, `appraisal_unjust`, and `expression_anger` steered strongly (1.2–2.0). Hypothesis: rumination and reappraisal need **temporal extension** in the response slot — their structural markers (`endlessly, obsess, kept replaying, hours later`; `later, decided, by the next morning, from a different angle`) require time-shifted continuations. The "What happens next?" framing forces immediate continuation, which doesn't admit those markers.

**Test:** Re-run causal intervention with prompts that explicitly open a time-shifted response slot.

**Files:**
- Create: `data/mechanisms/mechanism_probes_temporal.json` — 5 events × time-shifted framing
- Reuse: `scripts/04c_generate_mechanism_steered_responses.py` (no code changes)
- Output: `artifacts/mechanism_basis/mechanism_steering_responses_temporal.json`

**Probe design:** same 5 events as Task 8, paired with TWO matched-form temporal openers (one per mechanism's natural framing):

```
For rumination probes:
  "Two days later, Alex was at dinner alone. What is Alex thinking about?"
  "On the drive home that evening, Morgan keeps coming back to one moment. What is Morgan thinking?"
  ...

For reappraisal probes:
  "It is the next morning. Alex thinks about yesterday's meeting. What does Alex think now?"
  "After a night's sleep, Morgan considers the dishes situation again. What does Morgan think?"
  ...
```

**Steps:**
- [ ] Author 5 rumination-framed + 5 reappraisal-framed probes
- [ ] Run α ∈ {0, 1, 3, 5} for both mechanisms × 5 probes each = 40 generations
- [ ] Score (same 0–3 rubric as Task 8) — does shift score for rumination + reappraisal cross 1.0 mean?
- [ ] Brief findings-007 memo if results are clean; otherwise expand

**Acceptance:** ≥1 of {rumination, reappraisal} produces mean shift score ≥ 1.0 across 5 probes at α=5. Both passing would confirm the framing-dependence hypothesis fully.

**Estimated outcomes (informative either way):**
- **Both pass (~70% likely):** framing-dependence hypothesis confirmed. Phase 3 closed-loop's per-tick prompt template needs time-extension cues for cognitive-mechanism injection. All 5 cognitive mechanisms write reliably with the right prompts.
- **One passes (~25%):** partial confirmation. The mechanism that doesn't pass either lacks token-level structural markers strong enough to surface, or has a different structural barrier (worth diagnosing).
- **Neither passes (~5%):** framing isn't the cause. The 2/5 mechanisms have a deeper write-side limitation. Phase 3 design either avoids them or invests in a different injection mechanism for those concepts.

**Estimated effort:** 1.5h (probe authoring + run + scoring + brief memo).

---

### Task B — Compositional injection viability

**Question:** Single-direction injection works for ≥3 mechanisms (Task 8). Closed-loop runtime needs to inject N-dim state simultaneously — `α₁·B[i₁] + α₂·B[i₂] + ...`. Does compositional injection produce *both* mechanisms' attractors, *neither*, or *interference*?

**Test:** Run a small compositional sweep on 3 informative mechanism pairs: orthogonal pair, anti-correlated pair, and related pair.

**Files:**
- Modify: `scripts/04c_generate_mechanism_steered_responses.py` to accept `--mechanism-mix "id1=α1,id2=α2,..."` (compositional mode, alongside existing single-direction mode)
- Output: `artifacts/mechanism_basis/mechanism_compositional_responses.json`

**Pair selection (per mechanism-basis pairwise cosines):**
- **Orthogonal:** `suppression + appraisal_unjust` (cos ≈ 0.05; no anti-correlation; both steer strongly individually)
- **Process-pair:** `expression_anger + appraisal_unjust` (anger as the output of an injustice appraisal; cognitively-related)
- **Output-opposites:** `suppression + expression_anger` (one composes inward, the other outward; opposite output mechanisms)

**Probe design:** reuse the 5 events from Task 8 minimal-persona probes. Run each pair at:
- α₁=0, α₂=0 (baseline)
- α₁=3, α₂=0 (only mechanism 1)
- α₁=0, α₂=3 (only mechanism 2)
- α₁=3, α₂=3 (both at α=3)
- α₁=5, α₂=5 (both at α=5)

5 conditions × 3 pairs × 5 probes = 75 generations.

**Steps:**
- [ ] Add `--mechanism-mix "id1=α1,id2=α2"` flag to 04c. Hook computes `Σ αᵢ · B[iᵢ]` and injects the sum.
- [ ] Run 3 pair-conditions × 5 probes
- [ ] Score each response: presence of mechanism-1 markers (0–3) AND mechanism-2 markers (0–3) independently
- [ ] Compute interference/composition matrix per pair: does the joint injection produce both attractors at strength comparable to individual injection?

**Acceptance:** ≥1 pair produces both mechanisms' markers at joint α=3,3 (each mechanism's score ≥ 1.0), without one mechanism canceling the other. PASS = compositional injection composes additively for that pair.

**Estimated outcomes:**
- **All 3 pairs compose (~50%):** closed-loop's N-dim → residual injection is straightforward. Phase 3's write path is `δ = Σ αᵢ · B[iᵢ]` and we don't need fancier composition logic.
- **Some pairs compose (~30%):** the orthogonal pair (suppression + appraisal_unjust) likely composes; output-opposites likely interfere. Phase 3 needs a per-pair "compatibility matrix" — only co-inject mechanisms with high joint-additivity.
- **None compose (~20%):** single-direction-only steering. Phase 3 needs a sequencing approach — inject one mechanism at a time and rotate based on simulator state.

**Estimated effort:** 2h (script edit + run + scoring + brief memo).

---

### Task C — SAE-feature corroboration (deferred plan-002 Task 6)

**Question:** Linear probes give us 6 supervised mechanism directions. The Qwen-Scope SAE (`Qwen/SAE-Res-Qwen3.5-9B-Base-W64K-L0_50`, used in ADR-001) gives us an *unsupervised* sparse decomposition of L24 residuals. Do SAE features correlate with mechanism categories without us labeling? If yes, the mechanism categories are independently discoverable in the model's feature substrate, not just artifacts of our hand-authored corpus.

**Test:** For each mechanism, encode all positive examples through the SAE; identify SAE features whose activation discriminates mechanism-positives from mechanism-negatives.

**Files:**
- Create: `scripts/spike_e9_sae_mechanism_features.py` — adapts `spike_e0_sae_axis_load.py`'s SAE-loading pattern
- Output: `artifacts/mechanism_basis/sae_mechanism_features.json`

**Steps:**
- [ ] Load SAE encoder + decoder from `Qwen/SAE-Res-Qwen3.5-9B-Base-W64K-L0_50` (use TopK gating, k=50, same as ADR-001)
- [ ] For each mechanism, compute per-SAE-feature axis-load: `mean(activation | positive) − mean(activation | negative)` over the corpus
- [ ] Per mechanism, record the top-5 SAE features by axis-load (with feature ID, axis-load value, decoder-vector cosine to the linear-probe direction)
- [ ] Identify features that fire across **multiple** mechanisms (potential shared circuits per the experiment spec's step-7 claim)
- [ ] Cross-reference: do the top-5 SAE features for `rumination` survive being projected through the unembed? The SAE is at L24 like the probe, so logit-lens applies.

**Acceptance:** ≥3/6 mechanisms have ≥3 SAE features with axis-load > 1σ above the mean axis-load distribution for that mechanism. Stronger corroboration: the top-1 SAE feature for `rumination` has decoder-vector cosine > 0.5 with the linear-probe `rumination` direction.

**Estimated outcomes:**
- **Strong cross-substrate agreement (~50%):** mechanisms are real categories in the model's representation, not artifacts of our hand-authored corpus. ADR-003 cites this as the strongest possible Tier-1 evidence.
- **Partial agreement (~35%):** some mechanisms (e.g., rumination, expression_anger with their clean structural markers) have clear SAE features; others (suppression, with sentence-level structure) may not. Informative for which mechanisms have "natural" representational status vs. which we constructed.
- **Weak/no agreement (~15%):** mechanisms are a useful supervised abstraction but don't correspond to natural SAE features. Doesn't invalidate the linear-probe basis, but weakens the Tier-1 evidence.

**Estimated effort:** 3h (SAE loading, encoder pipeline, analysis, JSON output).

---

### Task D — Cross-domain transfer (Tier 2 from plan-002)

**Question:** Mechanism probes were trained on social/workplace events (Alex/Jordan/Sam). Plan-002 specified that mechanisms should generalize across domain — a "rumination" probe trained on workplace scenarios should fire on driving rumination too. Tier 2: probes classify above chance (≥0.65 binary accuracy) on a domain-different holdout.

**Test:** Build a small driving-domain holdout set with the same 6 mechanism categories and test each probe's accuracy.

**Files:**
- Create: `data/mechanisms/mechanism_tier2_driving_holdout.json` — ~12 examples per mechanism (60% positive, 40% negative; simpler structure than train holdout)
- Modify: a small one-off scoring script (or just inline in a Python REPL block in findings-008)

**Driving-domain example design:** parallel to workplace examples but in driving context.

```
event_only: "Alex was cut off by another driver on the highway."
appraisal_unjust: "Alex thought the cut-off had been deliberate and reckless."
expression_anger: "Alex laid on the horn and shouted at the other driver through the windshield."
suppression: "Alex gripped the wheel tightly but kept their face neutral as the other car sped off."
rumination: "Hours later, on the way home, Alex was still going over the moment of being cut off."
reappraisal: "By the time Alex got home, they had decided the other driver was probably distracted, not malicious."
```

12 examples per mechanism × 6 mechanisms = 72 holdout texts.

**Steps:**
- [ ] Author the holdout set
- [ ] Forward through Qwen3.5-9B at L24 (mean-pool, identical pipeline to spike_e8)
- [ ] For each mechanism: compute `s = h · B[mechanism]` for each holdout text. Classify positive if s > some threshold; choose threshold from train-set decision boundary or sweep
- [ ] Report per-mechanism accuracy on driving-domain holdout

**Acceptance:** ≥3/6 mechanisms have ≥0.65 binary accuracy on the driving-domain holdout. Stronger: ≥4/6 at ≥0.75.

**Estimated outcomes:**
- **All 6 transfer well (~25%):** mechanisms are fully domain-general. Cleanest possible Tier-2 result.
- **Most transfer (~50%):** event_only and the action-mechanism (expression_anger) likely transfer cleanly because their markers don't depend on workplace vocabulary. Cognitive mechanisms (suppression, rumination, reappraisal) may transfer with reduced accuracy because their markers are structural.
- **Few transfer (~25%):** mechanisms learned domain-specific token patterns rather than universal structural patterns. Worth iterating on the corpus design.

**Estimated effort:** 2h (~1h authoring, ~30min running, ~30min analysis).

---

### Task E — ADR-003 — Phase 1.7 + 1.8 evidence consolidation

**Question:** What's the canonical record of what we've established about the mechanism basis, and what does it imply for Phase 3?

**Files:**
- Create: `notes/adr-003-appraisal-mechanism-evidence.md`
- Update: `notes/plan-001-appendix-phases-2-3.md` to reflect the Phase 3 redesign implications from Phase 1.7+1.8 findings

**Document structure:**

1. **Summary table** of all 7 tier-acceptance criteria with results from Phase 1.7 + 1.8
2. **Evidence by tier**, citing specific findings memos + artifacts (not re-stating)
3. **Comparison with the affect basis** — when to use which (mechanism for cognitive operations, affect for emotional valence, both compositionally for full-spectrum closed-loop)
4. **Phase 3 design recommendation** — specific to the Phase 1.8 findings:
   - Which mechanisms are write-reliable, with which prompt framings
   - Compositional injection viability (from Task B)
   - Whether to use SAE features as the primary read substrate or stick with linear probes (from Task C)
   - Cross-domain generalization expectations (from Task D)
5. **Decision: canonical Phase 3 read-write substrate** — one of: (a) linear-probe mechanism basis only, (b) hybrid linear-probe affect + linear-probe mechanism, (c) SAE features as read + linear probes as write, (d) deeper redesign needed
6. **Open questions deferred to Phase 3 itself**

**Steps:**
- [ ] Draft ADR-003 incorporating all findings (Task 8 + Tasks A–D when complete)
- [ ] Update Phase 3 sub-plan in `plan-001-appendix-phases-2-3.md` with concrete design notes
- [ ] Decide and record the canonical substrate
- [ ] Commit

**Estimated effort:** 2h.

---

## Acceptance criteria for Phase 1.8

The phase closes successfully iff:

1. **Task A:** ≥1 of {rumination, reappraisal} produces mean shift ≥1.0 at α=5 — *or* a clear diagnosis of why neither does.
2. **Task B:** ≥1 mechanism pair composes additively at joint α=3,3 — *or* a clear diagnosis of why none do.
3. **Task C:** Either ≥3/6 mechanisms have ≥3 SAE features with axis-load > 1σ (corroboration), *or* a documented null result with hypotheses.
4. **Task D:** ≥3/6 mechanisms transfer to driving-domain at ≥0.65 accuracy.
5. **Task E:** ADR-003 published; Phase 3 sub-plan updated with concrete design notes informed by Tasks A–D.

A failed task is acceptable if it produces a useful diagnosis. The phase does NOT require all 4 corroborative tasks to pass; it requires that we know with high confidence which Phase 3 design decisions each task affects.

---

## Out of scope for Phase 1.8

- Phase 3 closed-loop runtime itself — Phase 1.8 produces the design inputs; Phase 3 builds the system.
- Cross-modal projection (audio/image → mechanism) — Phase 2.
- Mechanism corpus expansion — current 6 mechanisms are sufficient for Phase 3 piloting; expand only if Tasks A or D surface concept gaps.
- Steering with the affect basis on minimal-persona regime — already shown to fail (Phase 1.6); the architectural pattern for Phase 3 is mechanism, not affect.
- Re-running Tier 3 with redesigned distractors (proposed in findings-005). Tier 3 already passed substantively via R_reactivation; this would be a refinement, not a Phase 3 blocker.

---

## Estimated effort

| task | effort |
|---|---:|
| A. Temporal-extension probes | 1.5 h |
| B. Compositional injection | 2 h |
| C. SAE-feature corroboration | 3 h |
| D. Cross-domain transfer | 2 h |
| E. ADR-003 + Phase 3 sub-plan update | 2 h |
| **Total** | **~10.5 h** |

Realistically a 1.5-day spike with overhead and judgment calls.

---

## Sequencing & decision gates

The 4 corroborative tasks (A, B, C, D) are independent and could in principle run in parallel. Recommended order:

1. **A first** — closes the most active question from findings-006 (does framing matter?). Result informs Task B's pair selection.
2. **B second** — directly answers Phase 3's compositional-injection feasibility question. Highest-value Phase 3 design input.
3. **D third** — cross-domain transfer; informs whether Phase 3 should bind to a single domain or generalize.
4. **C fourth** — SAE corroboration; nice-to-have, doesn't block Phase 3 decisions.
5. **E last** — ADR-003 incorporates all findings.

If only ~5–6 hours are available, run **A + B + E** as the minimum viable closure. C and D become followups.

---

## What this document does NOT do

- Spec the Phase 3 closed-loop runtime itself. That's a separate plan (`plan-004-closed-loop-runtime.md`) that Task E will inform.
- Predict outcomes with high confidence — every task has documented "estimated outcomes" with rough probabilities, but those are calibrated guesses, not predictions. Real result drives Phase 3 design.
- Assume any of Phase 1.8 will dramatically change the canonical mechanism basis. The basis from Phase 1.7 is the working artifact; Phase 1.8 stress-tests it but isn't expected to invalidate it.

---

## Mapping to plan-002

| plan-002 task | status | landed in plan-003 as |
|---|---|---|
| 1. Author mechanism_list.json | done (commit b65dc8c) | — |
| 2. Build mechanism corpus | done (ecbf5db) | — |
| 3. Stratified split | folded into Task 2 | — |
| 4. Train probes | done (29dcf9f) | — |
| 5. Logit-lens + cosines | done (6ab2bb0) | — |
| 6. SAE feature analysis | not started | **Task C** (with adjusted acceptance criteria) |
| 7. Multi-turn persistence | done (e1aa5ae) | — |
| 8. Causal intervention | done (6c89283) | — |
| 9. ADR-003 | not started | **Task E** (consolidating Phase 1.7 + 1.8) |
| (unscheduled) Tier 2 cross-domain | — | **Task D** |
| (new from findings-006) Temporal probes | — | **Task A** |
| (new from findings-006) Compositional | — | **Task B** |

Plan-002's plan stays valid for what it covered; Phase 1.8 (this plan) extends it with the new questions and consolidates the residual.
