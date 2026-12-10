# ADR-003 — Appraisal mechanism basis as the canonical Phase 3 read-write substrate

**Date**: 2026-05-10
**Status**: Accepted
**Decision drivers**: Phase 1.7 (plan-002) + Phase 1.8 (plan-003) results — cumulative findings 002–010.
**Supersedes**: ADR-002's "the affect basis is shippable for Phase 2/3" recommendation in the *steering / write-path* dimension. ADR-002's read-side claims for the affect basis remain valid (15-concept basis still passes its own tier criteria); ADR-003 establishes that **mechanism features are the right write substrate for closed-loop runtime** while affect concepts remain a useful supplementary read view.

---

## Context

ADR-002 (2026-05-10 morning) accepted a 15-concept affect basis as the working substrate for downstream Phase 2/3 work, with documented limitations and four open iteration paths. Subsequently:

- **Phase 1.6** (findings-004) demonstrated that single-direction post-block residual injection on the *affect basis* at α∈{1, 3, 5, 8, 12, 16} **does not steer behavior** on Qwen3.5-9B post-trained — affect attractors compete with persona-prescribed affect baselines and the persona dominates at all α tested. Even at α=16 the model *compensates* (produces more persona-aligned output) rather than collapsing or shifting.
- **Phase 1.7** (plan-002, findings-005/006) built and validated a 6-concept *appraisal mechanism* basis (event_only, appraisal_unjust, expression_anger, suppression, rumination, reappraisal). Probe quality: 6/6 LOO ≥ 0.85, 5/6 holdout ≥ 0.75. Logit-lens: 5/6 clean. Pairwise cosines: 0 pairs > 0.7. Causal intervention at α=5: **3/5 mechanisms produce novel on-mechanism continuations** (suppression, appraisal_unjust, expression_anger). Multi-turn persistence: literal Tier 3 gate fails for rumination, but R_reactivation passes for 3/6 mechanisms (substantive multi-turn structure detected).
- **Phase 1.8** (plan-003, findings-007/008/009/010) tested four follow-up questions:
  - **Task A** (temporal-extension probes for rumination/reappraisal): FAIL with diagnosis. Time-shifted prompts elicit rumination as default, leaving no room for steering.
  - **Task B** (compositional injection): PASS for all 3 pairs tested, with a clear dominance hierarchy (suppression > expression_anger > appraisal_unjust) and probe-content sensitivity (~20% of probes admit compositional response).
  - **Task C** (SAE-feature corroboration): PASS at 6/6 with 31–49 features above 1σ each. Two cross-mechanism shared features (32519, 61697) confirm the experiment-spec "feature bundles" hypothesis — appraisal/reappraisal share an evaluation circuit; expression/suppression share an emotional-intensity circuit.
  - **Task D** (cross-domain transfer to driving): PASS with 6/6 mechanisms at AUC ≥ 0.94, four mechanisms at perfect AUC = 1.000. **Mechanism categories are domain-general, not corpus artifacts.**

Combined evidence base: 9 tier-acceptance criteria, 8 PASS, 1 substantive-PASS-literal-FAIL. Decisive case for the mechanism basis as Phase 3's canonical substrate.

---

## Decision

**Adopt the 6-mechanism appraisal basis (`qwen3.5-9b-post_layer24_mechanism_basis.npz`) as the canonical Phase 3 read-write substrate.**

The 15-concept affect basis (`qwen3.5-9b-post_layer24_basis.npz`) is **retained as a supplementary read view** — useful for affect-domain modeling within Phase 3 scenarios but **not used as a write target** because Phase 1.6 conclusively showed affect-direction injection doesn't override persona prompts at safe α magnitudes.

### Canonical configuration

- **Basis**: `artifacts/mechanism_basis/qwen3.5-9b-post_layer24_mechanism_basis.npz` (B ∈ ℝ^(6×4096), unit-norm rows, layer 24, response-mean pooling)
- **Mechanisms**: `event_only`, `appraisal_unjust`, `expression_anger`, `suppression`, `rumination`, `reappraisal`
- **Read path**: `s = h_layer24 · B[i]` per mechanism — produces a 6-dim mechanism state vector per generation step
- **Write path**: `δ = Σ αᵢ · B[mechᵢ]` injected post-block at layer 24, with per-mechanism α calibration (see below)
- **Steering-reliable mechanisms**: `suppression`, `appraisal_unjust`, `expression_anger`. Rumination and reappraisal are **read-only** in Phase 3 (don't reliably steer at α≤5; serve as observations of model state)

### When to use which basis

| use case | basis |
|---|---|
| **Cognitive-mechanism state tracking** (rumination persistence, suppression dynamics, reappraisal recovery) | mechanism basis |
| **Closed-loop write path** (modulating model behavior via injection) | mechanism basis (3 reliable mechanisms) |
| **Affect-style attractor characterization** (rage, equanimity, gratitude, etc.) | affect basis (read-only) |
| **Cross-modal projection** (Phase 2 — text/audio/image → affect labels) | affect basis (NRC-VAD, Russell circumplex compatible) |
| **Persona discrimination** (calm vs aggressive driver-monologue style) | affect basis (silhouette 0.574 in Phase 1.5) |
| **Domain-general appraisal classification** (workplace, driving, social) | mechanism basis (6/6 cross-domain AUC ≥ 0.94) |

---

## Evidence by tier

| tier | criterion | result | citation |
|---|---|---|---|
| 1 | probe LOO ≥ 0.85 (≥4/6) | PASS 6/6 | findings-006 |
| 1 | probe holdout ≥ 0.75 (≥4/6) | PASS 5/6 | findings-006 |
| 1b (logit-lens) | clean ≥4/6 | PASS 5/6 (suppression mixed) | findings-006 (`mechanism_basis_logit_lens_hand_inspection.md`) |
| 1b (SAE) | ≥3/6 with ≥3 features > 1σ | PASS 6/6 with 10× margin | **findings-010** |
| — | pairwise cos > 0.7 (≤2) | PASS 0 high-cos pairs | findings-006 |
| 2 | cross-domain AUC ≥ 0.65 (≥3/6) | PASS 6/6 (4/6 perfect) | **findings-009** |
| 3 (literal) | rumination R_persistence > 0 (p<0.05) | FAIL (sign reversed) | findings-005 |
| 3 (substantive) | multi-turn structure detected | PASS via R_reactivation 3/6 mechanisms p<0.05 | findings-005 |
| 4 (causal) | ≥1 mechanism shifts at α≤5 | PASS 3/5 (suppression, appraisal_unjust, expression_anger) | findings-006 |
| 4 ext (compositional) | ≥1 pair composes additively | PASS 3/3 pairs (~20% probes) | **findings-008** |

---

## Comparison with the affect basis

| dimension | affect basis (ADR-002) | mechanism basis (this ADR) |
|---|---|---|
| **rank** | 15 | 6 |
| **probe quality (LOO)** | 12/15 ≥ 0.85 | 6/6 ≥ 0.85 |
| **logit-lens cleanness** | 9/15 | 5/6 |
| **persona separability** | silhouette 0.574 | (not directly tested; expected lower since mechanisms aren't persona-bound) |
| **steerability at α≤16** | 1/100 (training-set retrieval only); persona dominates | 3/5 mechanisms shift at α=5 with novel content |
| **cross-domain transfer** | not tested | 6/6 AUC ≥ 0.94 |
| **multi-turn persistence** | not tested | substantive PASS (3/6 R_reactivation) |
| **compositional injection** | not tested | works for all 3 pairs tested, ~20% of probes |
| **SAE corroboration** | not tested | 6/6 above gate, with cross-mechanism shared features |

**The mechanism basis is the most thoroughly validated artifact in the project to date.** It has positive evidence for every claim Phase 3 needs; the affect basis has positive evidence on read-side properties but negative evidence on write-side.

---

## Phase 3 design recommendation (informed by Phase 1.8)

Drawing directly from findings-006/007/008/009/010, here are the concrete design notes for the closed-loop runtime:

### Read path

- `s = h_layer24 · B` produces a 6-dim mechanism state vector per generation step (or per N tokens, configurable).
- `event_only` baseline component is useful as a "narrative-bare" indicator — when high, the simulator knows the prompt is event-stating without internal reflection.
- Optional **SAE-feature read** as a second view: encode `h` through the SAE and read features 32519 (evaluation circuit), 61697 (intensity circuit), and any other shared/specific features the simulator wants to track. Two-view state representation.

### Write path

- **Steerable mechanisms (3/6)**: suppression, appraisal_unjust, expression_anger. These are the simulator's write knobs.
- **Read-only mechanisms (2/6)**: rumination, reappraisal. The simulator observes them but cannot reliably inject them at α≤5. They serve as **inputs to the simulator's appraisal rules** — e.g., "when rumination is high, increase suppression injection alpha."
- **Compositional injection**: `δ = α₁·B[suppression] + α₂·B[appraisal_unjust] + α₃·B[expression_anger]` is the canonical write expression. Per-mechanism α should be calibrated to overcome the dominance hierarchy:
  - Recommended starting point: α_appraisal = 5, α_anger = 4, α_suppression = 3 (weakest-dominance gets highest α to balance composition)
  - Empirical re-tuning during Phase 3 piloting expected.

### Persona regime

- **Closed-loop generates with a *minimal persona* prompt**, not a heavy persona like calm_commuter. Phase 1.6 showed heavy personas dominate steering. Phase 1.7 Task 8 used `"You are continuing this person's internal monologue. Respond in 1-3 sentences as that person would think — first person, present tense, brief."` and that's the right pattern.
- **Affective complexity in the prompt event** matters: Phase 1.8 Task B showed compositional steering only works on emotionally-rich events (probe 3 pattern). Closed-loop scenarios should provide enough situational complexity to admit multi-mechanism response space.

### Read-only mechanism integration

Rumination and reappraisal are read-only in this design. Treat them as **simulator inputs**, not outputs:
- High rumination read → simulator interprets as "subject is dwelling on event"; can adjust mechanism α weights, prompt new events, or trigger time-shift in the next prompt.
- High reappraisal read → simulator interprets as "subject is integrating event"; can taper down active mechanism injections.

This is *cleaner* than the original Phase 3 sketch's "all mechanisms read+write symmetrically" assumption. Different mechanisms play different roles in the loop.

### α-stability and collapse threshold

Phase 1.6 saw token collapse at affect-direction α=16; Phase 1.8 Task B with mechanism-pair joint α=5,5 (joint magnitude ~7) produced no collapse. The mechanism basis has higher α-headroom than the affect basis. Conservative cap: per-mechanism α ≤ 5; sum-magnitude ≤ 12 (keeps each mechanism's contribution coherent with the model's residual norms ~hundreds).

---

## Open iteration paths

Recorded for completeness; none block Phase 3:

1. **Test rumination/reappraisal with action-anchored or journal-frame probes** (~30 min each). Three candidate framings sketched in findings-007. If any produce mean shift ≥1.0, those two mechanisms graduate from read-only to steerable.
2. **Per-mechanism α calibration ablation** (~2 h). Sweep α weights to find the joint that produces balanced compositional response across more than ~20% of probes. Phase 3 piloting may absorb this into normal tuning.
3. **3-way and 4-way compositional injection** (~1 h). Tested only 2-way pairs in Phase 1.8 Task B. Phase 3 closed-loop will inject 3+ mechanisms; needs validation that dominance hierarchy doesn't cascade catastrophically.
4. **Decoder-side intervention from SAE features** (~3 h). Phase 1.8 Task C found weak decoder-cosine alignment between SAE features and linear probes (0.03–0.21). Try injecting SAE feature decoder vectors directly — does this produce different / cleaner steering than linear-probe injection? Could give Phase 3 a second write-side option.
5. **L24 hybrid with selective L28 layer overrides for specific mechanisms** (~2 h). Mechanism logit-lens at L24 is mostly clean (5/6), but suppression is mixed; could re-train suppression at L28 (analogous to Phase 1.5's rage_profanity hybrid attempt) and test if interpretability and steering both improve.

---

## Out of scope for this ADR

- Cross-modal projection (text/audio/image → mechanism). Phase 2.
- Closed-loop runtime implementation itself. Phase 3 (subject of `plan-004-closed-loop-runtime.md`, to be drafted).
- Phase 1.7+1.8 corpus expansion (adding more mechanisms beyond the 6). Defer until Phase 3 piloting reveals representational gaps.
- L28 hybrid for any mechanism — see iteration path #5 above.

---

## Decision summary

**Phase 3 closed-loop runtime is built on:**
- **Read substrate**: mechanism basis (6 directions) + optional SAE features (two-view)
- **Write substrate**: 3 reliable mechanisms (suppression, appraisal_unjust, expression_anger) via compositional injection
- **Generation regime**: minimal persona; affectively rich probes
- **State integration**: read all 6 mechanisms; write 3; rumination + reappraisal as read-only inputs to appraisal rules
- **α budget**: per-mechanism ≤ 5; sum-magnitude ≤ 12

This is a *cleaner* architecture than ADR-002's affect-basis-driven sketch. ADR-003 supersedes ADR-002 *for write-path Phase 3 design*. ADR-002's read-path role is preserved as supplementary affect characterization.

---

## Phase 1.7+1.8 close-out

The mechanism work spans 12 commits across 5 days (b65dc8c through 4e811a9), 11 findings memos, 2 plans, 4 new spike scripts (e7-e11), 1 generator (04d), and 1 corpus + holdout. The mechanism basis is the project's most thoroughly validated artifact. Phase 1 work formally closes with this ADR.

Phase 3 (closed-loop runtime) is now design-unblocked. The next plan (`plan-004-closed-loop-runtime.md`) can be drafted from this ADR's design recommendations.
