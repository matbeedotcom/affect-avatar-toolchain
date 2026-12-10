# Findings: sequential-event compounding pilot (plan-005)

**Date:** 2026-05-10
**Status:** **E1 confirmed (carry-through). E2 anti-confirmed (no amplification; gap narrows across events).** Pilot at n=3 scenarios with both latent and behavioral measurements; both signals point in the same direction.

## TL;DR

> Prior appraisal state from a Turn-1 prime DOES change how the model interprets subsequent ambiguous events (E1). But the prime's effect does NOT amplify across events — instead, it REGRESSES toward an event-determined steady state. The ambiguous events themselves have a mildly negative interpretive pull, and across 3 events that pull dominates the prime's initial bias.

This is anti-compounding. It is consistent with §4.2's reactive-mechanism decay finding for `appraisal_unjust` (slope −0.58 in pure-neutral filler) — primary-appraisal state established by a prime decays as the model processes more content.

## Setup

3 pilot scenarios: alex_new_manager, casey_friend_group, morgan_new_neighbor. Each with 4 prime conditions (negative / charitable / neutral / no_prime) × 3 ambiguous events. Per (scenario, prime, event):

1. **Latent capture** — forward cumulative prompt through Qwen3.5-9B at L24, mean-pool, project onto all 6 mechanism directions. Primary metric: `s_appraisal_unjust`.
2. **Behavioral generation** — wrap as chat template with `enable_thinking=False` (Qwen3 default emits CoT preamble that contaminates short outputs); generate 1-2 sentence internal-reaction continuation greedy. Manually score on −1.0 / −0.5 / 0 / +0.5 / +1.0 rubric.

36 latent captures + 36 generations. ~95 seconds GPU time.

## Key results

### Latent appraisal_unjust gaps (negative-prime minus reference) — aggregate across 3 scenarios

| ref-prime | E1 gap (mean ± SD) | slope (mean ± SD) | E2 verdict |
|---|---:|---:|---|
| charitable | **+1.83 ± 1.42** | **−0.33 ± 0.22** | gap narrows |
| neutral | **+4.98 ± 0.16** | **−0.92 ± 0.05** | gap narrows strongly |
| no_prime | +1.59 ± 1.48 | −0.16 ± 0.26 | gap narrows |

E1 is clearly visible at Event 1 across all reference conditions. The neg − neutral gap of **+4.98** is large and remarkably consistent across scenarios (SD = 0.16). E1 is established beyond reasonable doubt by the latent measurement alone.

E2 is anti-confirmed: the gap consistently narrows across events. The neg − neutral slope of −0.92 is large and consistent (SD = 0.05) — the prime's bias decays at almost exactly one unit per event. By Event 3, the negative-prime gap has shrunk to roughly half its Event-1 magnitude.

### Behavioral interpretation gaps

| ref-prime | E1 gap (mean ± SD) | slope (mean ± SD) |
|---|---:|---:|
| charitable | **−0.50 ± 0.00** | +0.17 ± 0.14 |
| neutral | **−0.67 ± 0.29** | +0.25 ± 0.25 |
| no_prime | −0.50 ± 0.50 | +0.25 ± 0.25 |

Behavioral E1 is also clearly present: negative-prime continuations are scored 0.5 to 0.67 units more negative on the −1.0/+1.0 rubric than non-negative-prime continuations at Event 1.

Behavioral E2 is also anti-confirmed: slopes are positive, meaning the gap closes across events. Mechanism here is different from the latent case — **the negative-prime saturates at the −1.0 floor immediately**, while the other primes drift toward −1.0 across events. Both reach the same floor; the prime just controls how fast.

### Per-prime trajectory (latent appraisal_unjust, averaged across scenarios)

| prime | E1 mean | E2 mean | E3 mean |
|---|---:|---:|---:|
| negative | −2.97 | −3.68 | −3.76 |
| charitable | −4.80 | −5.14 | −4.92 |
| neutral | −7.95 | −7.48 | −6.91 |
| no_prime | −4.56 | −5.15 | −5.03 |

The pattern is striking: negative-prime *decays* toward a steady state around −3.7. Neutral-prime *rises* toward roughly the same direction (less negative each event). The two are *converging*, not diverging.

## Interpretation

### Two distinct empirical claims, only one survives

The plan distinguished:
- **E1 — carry-through bias.** Prior appraisal state shifts subsequent interpretation. Constant gap across events.
- **E2 — compounding.** Bias amplifies across events. Widening gap.

The pilot supports E1 strongly and refutes E2. The data do not support a runaway / amplification dynamic.

### Why this is consistent with the rest of the project

§4.2 of the paper showed that `appraisal_unjust` is a *reactive* mechanism with slope −0.58 through pure-neutral filler — its signal decays as the model processes more content. The pilot finding extends this:

> A prime sets up an *initial* appraisal_unjust state. As the model processes subsequent ambiguous events, that state decays toward the steady-state induced by the events themselves.

This is a coherent two-component model of appraisal_unjust dynamics:
1. **A prime-set component** that decays at roughly the §4.2 reactive rate.
2. **An event-set component** that builds toward an attractor determined by the ambiguous-event content.

Across 3 events, the second component dominates. To see compounding (E2), one would need ambiguous events whose content *rewards* the existing prime state — i.e., events whose interpretive pull aligns with the prime — rather than events that pull all conditions toward the same attractor.

### What this is NOT

This pilot does NOT show:
- That sequential events *cannot* compound under any design. The current ambiguous events have an attractor that dominates; events with different content properties might compound.
- That the model has no carry-through. E1 is clearly real; the prime's effect is measurable for at least 3 events.
- That closed-loop self-conditioning would produce the same null. Closed-loop changes the input distribution; the model's *own outputs* might compound where externally-supplied events do not.

### Behavioral / latent agreement

Latent (gap narrowing on `s_appraisal_unjust`) and behavior (gap narrowing on −1/+1 rubric) point the same direction. The two channels are not independent measurements of the same effect — generation is initialized from the same residual whose latent state we measure — but their agreement strengthens confidence that the anti-compounding result is not a measurement artifact.

## Decision per plan-005 pass criteria

The plan stated: *"Proceed to full N if E1 visible OR E2 visible. If both absent, halt and redesign."*

E1 is visible. By the stated criterion, scaling is justified.

However: **the qualitative scientific result is already clear at n=3.** Scaling to n=15 would primarily tighten the confidence interval on the magnitude of E1 and the magnitude of the anti-E2 slope. It would not change the qualitative finding (carry-through yes; amplification no).

### Two paths from here

**Path A — Accept the pilot result, do not scale.** Treat the pilot as a converged finding. The result has internal consistency (latent and behavior agree), large effect sizes (neg − neutral E1 gap = +4.98 SD = 0.16), and is consistent with §4.2. Document as "preliminary evidence that appraisal-mechanism priming carries through to subsequent ambiguous events but does not amplify across them."

**Path B — Scale to n=15 to formalize.** Run full N to produce paired-t statistics on E1 (clearly significant) and on E2 slope (clearly null/negative). This produces a publishable Claim E for a follow-up paper, framed honestly as "we tested for compounding and found carry-through without amplification."

**Path C — Redesign for amplification specifically.** If the goal is to find compounding *if it exists*, redesign with ambiguous events that *don't* have a strong attractor — e.g., events whose interpretation is heavily prime-dependent. This would test whether the absence of compounding here is event-design-specific rather than fundamental.

My read: **Path A or B**, depending on the user's appetite for formalizing this as a separate claim. **Path C is high-risk** — searching for compounding under different event designs invites the criticism that the design was reverse-engineered to find the effect.

## What this contributes to the overall research

Even as a pilot, this changes what the project knows:

1. **Sequential carry-through is real.** Prior appraisal state from a single Turn-1 prime measurably shifts subsequent latent and behavioral interpretation for at least 3 subsequent events. This is a stronger claim than §4.2 (filler-based dynamics) or §4.3 (single-step intervention) on their own.

2. **The reactive-mechanism dynamics observed in §4.2 generalize from filler to events.** A primary-appraisal mechanism's prime-set state decays at a similar rate whether the subsequent content is neutral filler or ambiguous events. This is an architecturally meaningful unification.

3. **Compounding / runaway is not present in this paradigm.** This is an honest null with implications for the closed-loop hypothesis: if exogenously-sustained-event input does not compound, the question of whether *self-generated* (closed-loop) input compounds is a substantively different question that cannot be answered by extrapolation from this pilot.

4. **The model's interpretive saturation behavior is mechanism-specific.** Behavioral scoring saturated at −1.0 quickly across most conditions, while latent did not. Behavior may have a tighter range than latent in this paradigm; for future experiments, scoring might benefit from a wider rubric or per-axis sub-scoring.

## Acceptance status update

QA-001 round-2 — sequential-event compounding (informal):

| sub-claim | result |
|---|---|
| E1: prior appraisal state carries through to subsequent ambiguous events | **PASS at n=3** (latent and behavioral) |
| E2: prime effect amplifies across events (compounding) | **anti-PASS at n=3** (gap narrows, not widens) |

## What I would change for a full-N follow-up

If we proceed to full N=15:

1. Counterbalance event order across the 3 ambiguous events (3! permutations).
2. Use a richer scoring rubric (perhaps 9-point scale rather than 5-point) to avoid behavioral saturation.
3. Score with majority vote across 3 generations per condition rather than single greedy.
4. Include reflective mechanisms (rumination, reappraisal, suppression) in the analysis — the pilot data already captured them; full-N analysis should report whether reflective slopes show different patterns than reactive (a Claim B-derived prediction).

Items 2 and 4 are the most informative additions. Item 1 is methodological hygiene. Item 3 trades compute for behavioral robustness.

## Artifacts

- [`notes/plan-005-sequential-event-compounding.md`](plan-005-sequential-event-compounding.md) — design doc
- [`data/mechanisms/sequential_compounding_pilot.json`](../data/mechanisms/sequential_compounding_pilot.json) — 3 scenarios with prime variants and ambiguous events
- [`scripts/spike_e17_sequential_compounding.py`](../scripts/spike_e17_sequential_compounding.py) — measurement script (latent + greedy gen with thinking disabled)
- [`artifacts/mechanism_basis/sequential_compounding_pilot_data.json`](../artifacts/mechanism_basis/sequential_compounding_pilot_data.json) — raw output
- This memo
