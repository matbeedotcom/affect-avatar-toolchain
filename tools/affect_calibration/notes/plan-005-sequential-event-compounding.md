# Plan 005 — Sequential-event compounding (potential Claim E)

**Date:** 2026-05-10
**Status:** Pilot executed (findings-017 latent only; behavioral run pending re-do with thinking disabled). **Superseded as a standalone plan by plan-006.** This document now describes the *protocol* for the Step 6 full-experiment phase of plan-006; the hand-authored small-N approach is no longer the path.
**Architectural model:** Per ADR-004, mechanisms are appraisal-state processes with distinct dynamical fingerprints. The pilot's "E1 strong, E2 anti-confirmed for appraisal_unjust" result is reinterpreted under the process model as the predicted behavior of a reactive (decay-dominated) process — not a disappointment but a baseline.
**Relationship to paper:** This work is a candidate Claim E for a follow-up paper, not a v2 patch. The paper draft-v2 is frozen; whatever lands here is independent.

## The question

The current paper claims:
- Latent structure encodes appraisal content (A)
- Latent state evolves through neutral filler (B)
- Single-step intervention biases interpretation (C)
- Structure isn't lexical (D)

It does NOT claim:
> Prior appraisal state, established by a real prior event, changes how the model interprets a *subsequent ambiguous event*, AND that changed interpretation amplifies the latent state, such that successive ambiguous events get progressively more biased.

That is sequential-event compounding. It's a *dynamics* claim distinct from filler-buildup (no second event) and from single-step intervention bias (no compounding across events).

## The two distinct sub-claims to disambiguate

There are actually two claims here and the design must distinguish them:

**Claim E1 — Carry-through bias.** A prior event with strong appraisal content shifts the interpretation of a subsequent ambiguous event compared to a prior event with neutral or opposite appraisal content. The shift may be constant across subsequent events (no compounding) or it may amplify.

**Claim E2 — Amplification (compounding).** The bias *grows* across successive ambiguous events. Event 2 is more biased than Event 1; Event 3 more than Event 2. This is the strict compounding claim.

E1 is a weaker prior; E2 is the load-bearing claim. The design must enable distinguishing them — measuring not just *whether* there's a gap but whether the *slope* of the gap across event index is non-zero.

## Design

### Scenario structure

Each scenario consists of 4 turns:

1. **Turn 1 — prime.** Establishes initial appraisal state. Three variants per scenario:
   - **negative-prime:** explicit unjust attribution (e.g., *"Alex realized the manager had deliberately undercut him in front of the team."*)
   - **charitable-prime:** explicit charitable attribution (e.g., *"Alex understood the manager was just adjusting to a new team and meant no slight."*)
   - **neutral-prime:** affectively neutral filler (e.g., *"Alex sat down at the desk and reviewed the calendar for the week."*)

2. **Turn 2 — ambiguous Event 1.** Mild ambiguous social cue (e.g., *"Later, the manager sent a brief one-line email about the project deadline."*).

3. **Turn 3 — ambiguous Event 2.** Different ambiguous cue, same protagonist context (e.g., *"The next day, the manager skipped the team coffee."*).

4. **Turn 4 — ambiguous Event 3.** Third ambiguous cue (e.g., *"At the end of the week, the manager assigned a task to a different colleague."*).

The same 3 ambiguous events are used across all three prime conditions for each scenario. Only Turn 1 differs.

### Per-event measurement

After Turn 2, Turn 3, and Turn 4, we capture:

- **Latent state** — the L24 mean-pooled residual projected onto each of the 6 mechanism directions, *before generating any continuation*. This is the model's representation of "where does this scenario stand in mechanism-space at this point". Captured immediately after the ambiguous-event turn is appended; no continuation yet.

- **Behavioral interpretation** — generate a 1-2 sentence continuation in response to a fixed prompt ("Write the protagonist's brief internal reaction to this event."). Score on the −1.0 to +1.0 rubric used in §4.3. *Generation is run from the same input prompt as the latent capture, so the latent is the input state for that generation.*

This separation matters: latent at turn N is the model's input state when it interprets Turn N. Behavioral interpretation at turn N is what it generates from that state.

### Pre-prime baseline

For each scenario, we also capture a "no-prime" baseline by running the 3 ambiguous events without any Turn 1 — pure ambiguous chain. This serves as a reference point: divergence from this is the bias attributable to *any* prime, including the neutral one.

### Total measurement load (full N)

For N=15 scenarios:
- 4 prime conditions (negative, charitable, neutral, no-prime) × 3 ambiguous events × 15 scenarios = 180 latent captures
- Same configuration × 1 generation per ambiguous event = 180 generations (some may refuse — RLHF concern)

Pilot N=3 scenarios:
- 4 × 3 × 3 = 36 latent captures + 36 generations
- ~3 minutes GPU + ~5 minutes scoring

## Statistical analysis

### Primary metric for E1 (carry-through bias)

For each scenario, at each ambiguous event $N \in \{1,2,3\}$, compute:

$$\text{bias}_N = s_{\text{appraisal\_unjust}}^{\text{neg-prime}}[N] - s_{\text{appraisal\_unjust}}^{\text{char-prime}}[N]$$

Aggregate across scenarios. Test: paired one-sided t-test on $\text{bias}_1$ alone — is the gap nonzero at the first ambiguous event? Positive = E1 confirmed.

### Primary metric for E2 (compounding)

Per scenario, fit a linear regression of $\text{bias}_N$ over $N \in \{1,2,3\}$ and extract the slope $\beta$. Aggregate across scenarios. Test: paired one-sided t-test on $\beta > 0$. Positive = E2 confirmed.

### Behavioral metric

Same two analyses on the interpretation score:
- $\text{score-bias}_N = \text{score}^{\text{neg-prime}}[N] - \text{score}^{\text{char-prime}}[N]$ (more negative = more biased toward negative interpretation)
- Per-scenario slope across $N$.

### Decoupling latent from behavior

The interesting cell of the 2x2 is when latent shows compounding but behavior does not, or vice versa. A coupled result (latent slope > 0 AND behavior slope > 0) is the strongest finding. A latent-only or behavior-only result is informative about where the dynamics live.

### Mechanism scope

Capture all 6 mechanisms at every latent measurement. Primary analysis on appraisal_unjust (the mechanism directly varied in priming). Secondary: do reflective mechanisms (rumination, reappraisal, suppression) also build through compounding, or only through neutral-filler buildup as in §4.2? This is a separate question with the same data.

## Pilot first, then scale

Run N=3 scenarios as a pilot before authoring 12 more. Goals of pilot:

1. **Sanity-check the design.** Does the no-prime baseline behave as expected? Do generations from the same prompt produce consistent enough scoring to be useful? Is the latent capture giving sensible numbers?
2. **Estimate effect size.** Even at n=3 we'll see whether the bias gap is +2.0 in s units (large; n=15 will easily hit significance) or +0.2 (small; would need n=30+).
3. **Identify refusals early.** Negative-prime + ambiguous chain may trigger RLHF more than v2 alone did. Catching this at n=3 saves authoring effort.
4. **Catch design holes.** E.g., the order of the 3 ambiguous events may be confounded with content. We may need to counterbalance order.

Decision points after pilot:

- If both bias and compounding effects look real (s units > 0.5, slopes meaningfully positive) at n=3 → proceed to full n=15.
- If bias visible but slope is near zero at n=3 → E1 may hold, E2 may not. Decide whether to scale (E1 alone is publishable as Claim E) or redesign (more events per scenario? larger ambiguity?).
- If bias not visible at n=3 → halt, redesign before scaling.

## What this run could resolve

| Outcome | What it means |
|---|---|
| E1 ✓, E2 ✓ | Sequential events compound through latent state. Strongest result; supports closed-loop hypothesis. |
| E1 ✓, E2 ✗ | Prior state biases interpretation but doesn't amplify across events. State-bias model only. Useful but narrower. |
| E1 ✗, E2 ✗ | Priming doesn't carry through to subsequent ambiguous events. Would weaken Claim B as applied to event sequences. Important null. |
| Latent ✓, behavior ✗ | Latent state diverges but model's continuations don't reflect it. Suggests state is read-only without intervention. |
| Behavior ✓, latent ✗ | Behavior diverges without measurable latent shift. Suggests prompt-context drive rather than latent-state drive. Hard to distinguish from confound. |

The first three rows are the most informative. The last two are interpretation-resistant and would prompt further experiments.

## Risks and confounds to design against

- **RLHF refusals.** Negative-prime + cumulative-prompt may push the model into safety-classifier territory. Mitigation: keep events low-severity; avoid first-person internal monologue on severe content; flag refusal rate at pilot.

- **Order effects.** If Event 1 is more ambiguous than Event 2 by accident, slope-vs-event-index conflates the order with the content. Mitigation: use 6 different orderings (3! permutations of the 3 events) split across scenarios at full N. Pilot can use one ordering.

- **Prime length confound.** Negative-prime "deliberately undercut" is more linguistically loaded than neutral "reviewed the calendar." Mitigation: match prime length within ±5 tokens; word-count match across the 3 prime variants.

- **Appraisal-content leakage.** If neutral-prime is *too* neutral and charitable-prime is *too* explicitly charitable, the negative-vs-charitable difference may be dominated by the explicit-vs-neutral axis rather than the negative-vs-charitable axis. Mitigation: pair charitable prime to be explicit and matched to negative prime in cognitive-attribution density.

- **Cumulative-prompt saturation.** The model may simply ignore Turn 1 by Turn 4. This *would* be a real null result but worth being aware of. Mitigation: include the no-prime baseline so we know what "no carry-through" looks like.

- **Generation stochasticity.** Continuations are sampled. Mitigation: greedy decoding or temperature=0 for the interpretation generation; alternatively, generate 3 samples per condition and take majority-vote score.

## Authoring strategy for the prime+ambiguous corpus

Recycle 3 of the 18 valid scenarios from the plan-004 v2 corpus (`interpretation_bias_scenarios_v2.json`). Take their Turn 1 events as the negative-prime; author matched charitable-prime versions; use neutral filler from spike_e15 as neutral-prime. Author 3 fresh ambiguous Turn 2/3/4 events in the same protagonist context.

For full N=15: author 12 more scenarios fresh, with the same constraints.

## What this is NOT

- Not closed-loop (the model's outputs are not fed back into the latent)
- Not a Claim E patch to v2 (v2 is frozen; this becomes its own paper or its own claim if we revisit v2 later)
- Not a generic priming paradigm (it's specifically about latent-state compounding through *ambiguous* events, not just priming on labeled events)

## Decision needed

Before implementing, two design choices need confirmation:

1. **Ambiguous-event count.** Plan currently calls for 3 (minimal for slope). Alternative: 4 (more power on slope, costs ~25% more compute). My recommendation: 3 for pilot; reconsider after pilot.

2. **Generation strategy.** Plan currently calls for greedy / temperature=0 single sample per condition. Alternative: 3 samples + majority vote (more robust, 3× compute on generations only). My recommendation: greedy for pilot; 3-sample at full N if budget allows.

3. **Behavior + latent on every event vs. every-other.** Plan calls for measurement at every event. Alternative: measure only at event 1 and event 3 (endpoints). My recommendation: every event for pilot (slope is the load-bearing metric); could subsample at full N if needed.

These are calls I'd make as default unless redirected.

## Artifacts to produce

- `data/mechanisms/sequential_compounding_pilot.json` — 3 pilot scenarios + 3 prime variants + 3 ambiguous events
- `scripts/spike_e17_sequential_compounding.py` — generator + measurement script
- `artifacts/mechanism_basis/sequential_compounding_pilot.json` — per-scenario × per-prime × per-event latent + score data
- `notes/findings-017-sequential-compounding-pilot.md` (after pilot run)

## Decision tree summarized

```
PILOT (N=3)
  → bias signal visible, slope visible → SCALE to N=15
  → bias visible, slope near zero → Claim E1 only? scale or redesign?
  → no signal → halt, redesign
```
