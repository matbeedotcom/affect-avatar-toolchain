# Findings: temporal-extension probes (Phase 1.8 Task A) — diagnosis, not pass

**Date:** 2026-05-10
**Status:** Literal gate FAILS for both rumination and reappraisal at α=5. The failure is a useful diagnosis: temporal-extension framing *creates* the rumination it was meant to admit.

## Setup

5 events × {rumination, reappraisal} × {α=0, 1, 3, 5} = 40 generations. Probes: same 5 events as Task 8 minimal-persona, with the framing replaced by "Earlier today/this afternoon, [event]. It is now later that evening. What is [person] thinking?"

Hypothesis from findings-006: rumination + reappraisal didn't steer in Task 8 (mean shifts 0.4 and 0.2) because the "What happens next?" framing forced immediate continuation, which doesn't admit temporal markers. Predicted that "later that evening" framing would let those markers surface.

## Result

| mechanism | mean shift score (α=5 vs α=0) | gate (≥1.0) |
|---|---:|---|
| rumination | 0.6 | **FAIL** |
| reappraisal | 0.6 | **FAIL** |

Some shifts at α=5 are real (probe 0 rumination produced "I replay those words... echoing the harshness"; probe 4 reappraisal produced "I just need to get through the rest of the night without spiraling"), but the average shift across 5 probes doesn't cross the threshold for either mechanism.

## What actually happened

The temporal-extension framing **elicited rumination as the default response**, regardless of α. Every α=0 baseline contains explicit rumination markers:

- Probe 0 baseline: *"My stomach still churns from the sting of those words, replaying every harsh syllable in my head. I can't stop wondering..."*
- Probe 4 baseline: *"I can't stop replaying those words in my head, wondering if I finally crossed an invisible line..."*
- Probe 3 baseline: *"My stomach feels like it's dropping, and I'm staring at the ceiling wondering if I ever stood a chance..."*

Three baselines explicitly contain *kept/can't stop/replaying/still/staring at the ceiling* — the exact tokens the rumination probe was trained on. This is a ceiling effect: rumination steering can't add what's already maximally present, and reappraisal steering has to *override* a strong ruminative default with reframe markers.

## Diagnosis

The findings-006 hypothesis was specifically: *temporal-extension framing should ADMIT temporal markers*. That part is true — the prompt does admit them. What we missed: post-trained Qwen3.5-9B has been heavily RLHF'd to produce empathetic, reflective internal monologue when given a "what is this person thinking later in the day" prompt. Under any time-shifted framing, the model defaults to *rich ruminative continuation* — giving steering nowhere to go for rumination, and a strong baseline to override for reappraisal.

This refines the framing-dependence hypothesis:

> ~~Rumination/reappraisal need temporal-extension framing to admit their markers.~~
>
> **Updated:** Rumination/reappraisal need framings that **admit their markers without already eliciting them as baseline**. Time-shifted internal-monologue prompts (this experiment's framing) admit AND elicit rumination — they fail as a discrimination test.

## What would actually pass the test

Three candidate framings that might decouple admission from elicitation:

1. **Action-anchored ("doing one thing while thinking")** — "Hours later, Alex is washing dishes and thinking. Their thoughts:" — action gives the response a non-rumination anchor; thinking-clause admits both rumination and reappraisal. Untested.
2. **Third-person omniscient** — "Several hours after the meeting, here is what was true of Alex: ..." — invites observation of state, not narration of inner experience. May reduce rumination ceiling. Untested.
3. **Journal entry framing** — "Later that night, Alex writes one sentence in their journal about today. Alex writes:" — journal admits both ruminative entries ("can't stop thinking about...") and reappraisal entries ("looking back, I realize..."). May be the cleanest discriminator. Untested.

Each would take ~30 min to test. Plan-003 budgeted 1.5h for Task A; we've spent ~30 min on the failed framing. The remaining hour could test one or two of these candidates.

## Decision

**Move on to Task B.** Reasons:

1. Plan-003 explicitly says "A failed task is acceptable if it produces a useful diagnosis." This is a useful diagnosis — we now know that *the framing problem from findings-006 isn't solved by adding temporal extension*. Closed-loop runtime design should not assume rumination/reappraisal can be cleanly steered in any framing tested so far.
2. Task B (compositional injection) is the highest-information remaining experiment for Phase 3 design. It directly tests whether `α₁·B[i₁] + α₂·B[i₂]` composes — the load-bearing question for the simulator's write path.
3. If Task B succeeds (compositional injection works for *any* mechanism pair), Phase 3 can be built using the 3 mechanisms that DO steer reliably (suppression, appraisal_unjust, expression_anger). Rumination and reappraisal can be reads-only inputs to the simulator without needing direct write capability.
4. If Task B fails entirely, we're forced to redesign Phase 3's write substrate regardless. Investing more in Task A wouldn't change that conclusion.

The candidate framings (action-anchored, third-person, journal) are recorded here for follow-up if Task E's ADR-003 needs stronger Task A evidence.

## Implications for Phase 3

- **Steerable mechanisms:** suppression, appraisal_unjust, expression_anger (from Task 8 + findings-006).
- **Read-only mechanisms:** rumination, reappraisal — useful as observations of model state but not reliable as injection targets at α≤5 with the framings tested.
- **Closed-loop architecture sketch:** simulator state observes all 6 mechanisms; simulator writes only via the 3 reliably-steerable ones. Rumination/reappraisal influence the simulator's *appraisal rules* (e.g., "if rumination is high, increase the suppression-injection alpha") rather than being directly injected.

This is actually a *cleaner* architecture than the original "all 6 mechanisms read+write symmetrically" sketch. Different mechanisms play different roles in the loop.

## Acceptance status update

| Phase 1.8 task | gate | result |
|---|---|---|
| **A** | ≥1 of {rumination, reappraisal} mean shift ≥ 1.0 at α=5 | **FAIL** (both 0.6) — diagnosis below |
| B | ≥1 mechanism pair composes additively | pending |
| C | ≥3/6 mechanisms have ≥3 SAE features axis-load > 1σ | pending |
| D | ≥3/6 mechanisms ≥0.65 driving-domain accuracy | pending |
| E | ADR-003 published; Phase 3 sub-plan updated | pending |

Plan-003's Phase 1.8 acceptance philosophy: *"A failed task is acceptable if it produces a useful diagnosis."* — diagnosis recorded. Phase 1.8 continues.

## Artifacts

- `data/mechanisms/mechanism_probes_temporal.json` — 5 events × time-shifted framing
- `artifacts/mechanism_basis/mechanism_steering_temporal_responses.json` — 40 generations
- This memo
