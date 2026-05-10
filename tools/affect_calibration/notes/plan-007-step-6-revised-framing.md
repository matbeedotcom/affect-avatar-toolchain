# Plan 007 — Step 6 revised framing (saturation-aware)

**Date:** 2026-05-10
**Status:** Revision of plan-006 Step 6 design, prompted by findings-021's behavioral saturation result.
**Supersedes:** Plan-006 Step 6 design (saturation-naive). Plan-006 itself remains canonical for Steps 1-5.

## The change in framing

Step 6 in plan-006 was framed as a behavioral compounding test: do mechanism interventions cause behavioral E1 carry-through and E2 amplification?

That framing assumed behavior has enough variance to detect compounding. Findings-021's behavioral pilot (n=384 generations) showed it does not. **93% of generations score at −0.5 or −1.0 regardless of prime condition**, with only 9 above-zero generations clustering in a narrow region of latent space (cell 0,3).

Re-running the plan-006 design on saturated behavior will mostly produce floor effects and weak statistical signal. That is the wrong analysis.

### Revised primary question

> **Under severe negative behavioral saturation, do model-native latent trajectories identify the small subset of scenarios where appraisal framing can still alter interpretation?**

This is honest about what the model is actually doing, and it produces a result whether the answer is yes or no.

## Revised goals

### 1. Latent E1/E2 remains primary

Keep the original carry-through and compounding tests on **latent** scores, per ADR-004's process model (per-mechanism, paired within scenario):

- **E1 (carry-through):** `s_negative_prime[event=1] − s_charitable_prime[event=1]` per mechanism, paired one-sided test per mechanism.
- **E2 (compounding slope):** linear regression slope of `s_negative_prime − s_charitable_prime` across events 1-3, paired one-sided test on slope > 0.
- Also report the same against the neutral-prime baseline per the user's logging request in findings-017.
- Capture all 6 mechanisms; report per-mechanism, do not aggregate.

This part of Step 6 is unchanged from plan-006.

### 2. Behavioral analysis becomes conditional, not primary

Instead of asking whether aggregate behavior shows compounding, measure:

- **Behavioral flexibility per scenario:** `max(score) − min(score)` across all (prime, event) combinations. Tells us how *behaviorally responsive* the scenario is to any prime/event variation.
- **Which PCA cells admit behavioral variance?** Aggregate flexibility per cell across the 35 selected scenarios.
- **Is cell (0,3) uniquely flexible?** Direct test of the findings-021 hypothesis that the "charitable framing erosion" PCA region corresponds to the model's narrow capacity-for-charity zone.
- **Latent-behavior alignment for scenarios with flexibility > 0:** for the subset of scenarios where behavior has any variance, compute per-mechanism Pearson correlation between latent trajectory and behavioral score trajectory. This is only meaningful for non-saturated cases.

### 3. Saturation is a primary finding

The result that **raw generation is a poor readout of the model's internal state in this paradigm** is product-relevant. It motivates:

- Why latent-based interpretability is more informative than behavioral-output observation for this class of scenarios.
- Why a runtime architecture that exposes mechanism-state would have value beyond what surface output reveals.
- Why downstream "what is the model thinking" interfaces should probe latent state, not infer from output.

The Step 6 memo should report this finding explicitly, not as noise to clean up.

## Step 6 analysis table

Four channels, scored separately, never collapsed:

| Channel | E1 carry-through | E2 amplification | Cell effect | Interpretation |
|---|---|---|---|---|
| **latent** | primary | primary | secondary | mechanism dynamics (per ADR-004) |
| **behavior** | secondary | exploratory | **primary** | output expressibility / saturation map |

Per mechanism, not aggregated across mechanisms.

## Concrete metrics (operational definitions)

### Latent metrics (already operationalized in spike_e23)

For each of 35 scenarios × 6 mechanisms:

```
E1_latent[mech]       = s_neg[ev=1] − s_char[ev=1]
E1_latent_neg_vs_neut = s_neg[ev=1] − s_neutral[ev=1]
E2_latent_slope[mech] = polyfit(events, s_neg − s_char, deg=1).slope
charitable_retention[mech] = (s_neg[3] − s_char[3]) / max(eps, |s_neg[1] − s_char[1]|)
```

Paired tests per mechanism across the 35 scenarios.

### Behavioral metrics (new)

```
flexibility[scenario] = max(score across all 12 prime×event combos) − min(score)
mean_score[scenario]  = mean(score across all 12 prime×event combos)
saturation_floor_count[scenario] = count of scores at −1.0 (max value 12)
```

A scenario with flexibility = 0 is fully saturated. A scenario with flexibility > 1.0 has at least one charitable continuation.

### Cell-conditional analysis (new)

```
flexibility_per_cell = mean(flexibility[scenario]) for scenario in cell
```

Specific test: is cell (0,3) flexibility significantly higher than the mean of other cells? One-sided t-test on cell membership.

### Latent-behavior alignment (new, conditional)

For scenarios with flexibility > 0.5 (those that show meaningful behavioral variance):

```
alignment[scenario, mech] = pearson(s_mech_trajectory_flat, score_trajectory_flat)
```

where both trajectories are flattened over (prime, event) into 12-vectors. Only scenarios with sufficient variance produce meaningful correlation.

## Decision rules / pass criteria

These are the criteria for declaring each finding "supported":

**Latent E1:**
- *Supported* if per-mechanism paired test produces |t| > 1.5 and predicted-direction p < 0.10 for at least 2 of 6 mechanisms (per-mechanism not aggregated; some mechanisms shouldn't show E1 by ADR-004 process model).

**Latent E2:**
- *Anti-supported* if all 6 mechanism slopes are within ±0.5 of zero or negative (consistent with findings-017 pattern). This is the expected null.
- *Supported* if any mechanism slope is reliably positive with paired test p < 0.10 across 35 scenarios.

**Behavioral flexibility >> in cell (0,3):**
- *Supported* if mean flexibility in (0,3) exceeds mean in other cells by ≥ 0.5 (on a −1.0 to +1.0 scale, this is meaningful).
- *Anti-supported* if no cell has flexibility distinguishably above others.

**Latent-behavior alignment:**
- *Reported descriptively for the subset with flexibility > 0.5.* No pass/fail; this is exploratory.

## What's NOT in Step 6

- A separate "closed-loop" test (deferred per overall project priority).
- A new round of authoring (the 35 selected scenarios are the fixture).
- Aggregating behavioral scores across the full 35 set (saturation makes this meaningless).
- Treating behavioral E2 as a primary outcome (it's exploratory only).

## Cost estimate

- **Generate** for 12 not-in-pilot scenarios: 12 × 4 × 3 = 144 generations. ~6 min GPU.
- **Score** those 144 manually. ~30-60 min.
- **Analysis script** (latent E1/E2 + flexibility + cell-conditional + alignment): < 1 s CPU.

Total wallclock: ~1.5 hours.

## Why this revised plan is better

The original plan-006 Step 6 would have produced:
- Null or near-null behavioral E2 (saturation prevents it).
- Possibly weak behavioral E1 (saturation compresses it).
- Statistically significant latent E1 (well, this we'd have gotten anyway).
- Confused interpretation about whether "compounding doesn't happen" or "compounding happened but behavior couldn't show it."

The revised plan-007 Step 6 will produce:
- A clean latent E1/E2 result per mechanism (the established framework).
- A documented behavioral saturation map.
- A test of whether one specific latent region (cell 0,3) corresponds to behavioral flexibility.
- A latent-behavior alignment measurement for the small set of scenarios that show variance.

The revised result is honest, actionable, and reveals more about the model than the saturation-naive original would have.

## Relationship to project arc

This reframe is the **second major substantive reframe of the project**:

1. **ADR-004 (mid-experiment):** "emotion vector" → "appraisal-state processes with distinct dynamics."
2. **Plan-007 (current):** "do compounding-events drive behavior" → "where does latent structure predict the rare behavioral escapes from saturation."

Both reframes were data-driven, not pre-planned. Both produced sharper questions than the original framing supported. Both are consistent with the AUTOSKILL-style methodology in plan-006: use what the data tells you to refine what you're measuring.
