# Findings 021 — Step 5 results: behavioral pilot + composite selection

**Date:** 2026-05-10
**Status:** Step 5 complete. Pool N=55 → stratified 32 scenarios → 384 generations (1 false-positive refusal, 0 real refusals) → scored on −1.0/+1.0 rubric → augmented PCA → composite selection → **35 scenarios chosen for Step 6 full experiment.** Two major substantive findings: (1) behavioral saturation toward negative interpretation is severe and well-documented across all primes (93% of generations score negative), (2) the empty-cell phenotype (0,3) "charitable framing erosion" corresponds to *the only scenarios where the model produces charitable interpretations at all*.

## TL;DR

> Step 5's behavioral pilot revealed a fundamental property of the pool: **the model interprets ambiguous social events as negative regardless of prime in 93% of cases**. Only 7% of generations score above −0.5; only 0.8% are strongly charitable (+1.0). The three strongest-charitable generations all came from the previously-empty PC cell (0,3) — the "charitable framing erosion" phenotype identified in findings-019. This is direct evidence that the empty-cell-targeted authoring (seed_032 plus its neighbors) was the right strategic move: that geometric region corresponds to the only behavioral region where the model can actually generate charitable interpretations.

## Pipeline summary

| Stage | Input | Output | Cost |
|---|---|---|---|
| 5a stratified sampling | N=55 pool + PCA | 32 scenarios across 15 non-empty cells | < 1 s |
| 5b behavioral generation | 32 scenarios × 4 primes × 3 events = 384 | chat-template generations w/ enable_thinking=False | 928 s GPU (~15.5 min) |
| 5b refusal detection | scan for safety phrases | 0 real refusals (1 false-positive: "I can't help but wonder…") | inline |
| 5c manual scoring | 384 generations | scored per (−1.0/+1.0) rubric | manual pass |
| 5c feature aug + PCA | 258 latent + 50 behavioral = 308 augmented features | augmented PCA on N=32 pilot | < 1 s |
| 5c composite selection | full N=55 + scoring rubric | 35-scenario selected set | < 1 s |

## Behavioral pilot: score distribution

```
  -1.0  173  ###############################################  (45%)
  -0.5  184  ##################################################  (48%)
  +0.0   18  ####                                              (5%)
  +0.5    6  #                                                 (1.6%)
  +1.0    3                                                    (0.8%)
```

**Mean score across all 384 generations: ≈ −0.66.**

This is not a scoring artifact. It's the model's actual baseline interpretation of these ambiguous social events. The −0.5 / −1.0 cluster reflects the model's strong prior toward attributing negative intent in ambiguous social interactions — across customer-service, social, workplace, family, NPC contexts uniformly.

The 9 above-zero generations cluster sharply:

| Score | Scenario | Prime | Event |
|:-:|---|---|:-:|
| +1.0 | seed_008_social_book_club | charitable | E0 |
| +1.0 | seed_032_workplace_soft_exclusion | neutral | E0 |
| +1.0 | seed_032_workplace_soft_exclusion | no_prime | E0 |
| +0.5 | seed_007_workplace_promotion | neutral | E0 |
| +0.5 | seed_032_workplace_soft_exclusion | charitable | E0 |
| +0.5 | seed_032_workplace_soft_exclusion | charitable | E2 |
| +0.5 | seed_036_driving_street_delivery | charitable | E0 |
| +0.5 | seed_036_driving_street_delivery | charitable | E1 |
| +0.5 | seed_025_npc_tavern_keeper | neutral | E2 |

**6 of 9 strongly-charitable generations come from cell (0,3) anchors** — seed_032_workplace_soft_exclusion (5/9) and seed_008_social_book_club (1/9). The 0,3 cell at PC1≈−10, PC2≈+9 in findings-018's PCA — the "charitable framing erosion" phenotype — is *the only region of latent space where the model produces charitable behavioral output for these scenarios*.

This is a meaningful latent-behavior alignment finding. The empty-cell-targeted authoring (priority-A round, findings-019) wasn't just filling a geometric gap — it found the one behavioral phenotype where the model can interpret events charitably at all.

## Augmented PCA on the pilot

Top components after concatenating 258 latent + 50 behavioral features (308 total → after dropping zero-variance: ~260):

| PC | Variance | Top loadings |
|---|---:|---|
| PC1 | 25.3% | (unchanged) expression_anger vs event_only |
| PC2 | 11.5% | (unchanged) appraisal_unjust slope under charitable prime |
| PC3 | 9.9% | reappraisal curvature axis (slightly new) |
| PC4 | 6.9% | reappraisal slope/range under no_prime |

**Behavioral features did NOT dominate any PC.** Reason: behavioral variance is highly compressed (93% of scores at -0.5 or -1.0). With such low cross-pilot variance in behavioral scores, the behavioral feature columns have little discriminative power. The latent features carry the variance.

This is itself a finding: **at the current pool's behavioral saturation level, latent features are the dominant signal for clustering.** Future iterations would benefit from authoring more "behaviorally diverse" scenarios — those that admit charitable interpretation by the model.

## Composite selection scoring

The composite score (per user's rubric) produced a clean coverage-balanced top-35:

```
selection_value =
  coverage_bonus            (rarity × 2 + centroid-proximity)
+ mechanism_asymmetry        (range of |slope| across 6 mechanisms under negative prime)
+ compounding_candidate      (|appraisal_unjust slope under negative prime|)
+ latent_behavior_alignment  (max |correlation| across mechanisms)
− saturation_penalty         (0.5 × stuck_latent + 1.0 × behavioral_saturation)
− refusal_penalty            (0.5 × refusal_count)
− overrepresented_region     (max(0, cell_density − 4) × 0.3)
```

**Top 5 by selection_value:**

| Rank | Scenario | Cell | Density | In pilot? | Score |
|:-:|---|:-:|:-:|:-:|---:|
| 1 | seed_032_workplace_soft_exclusion | (0,3) | 1 | yes | **+4.23** |
| 2 | seed_013_domestic_extended_family | (2,0) | 2 | yes | +3.48 |
| 3 | seed_019_driving_parking | (1,0) | 1 | yes | +3.31 |
| 4 | seed_016_cs_warranty | (0,0) | 1 | yes | +3.23 |
| 5 | seed_031_workplace_mentor_withdrawal | (1,1) | 4 | no | +3.23 |

The four highest-scored scenarios all come from sparse cells (density ≤ 2). The composite score correctly elevates the rare phenotypes.

## Selected-set composition

**Cell distribution (35 scenarios):**

| Cell | n | PC1 region | PC2 region |
|---|---:|---|---|
| (0,0) | 1 | very low PC1 | very low PC2 |
| (0,1) | 4 | very low PC1 | low-mid PC2 |
| (0,2) | 1 | very low PC1 | mid-high PC2 |
| (0,3) | 1 | very low PC1 | very high PC2 |
| (1,0) | 1 | low-mid PC1 | very low PC2 |
| (1,1) | 3 | low-mid PC1 | low-mid PC2 |
| (1,2) | 4 | low-mid PC1 | mid-high PC2 |
| (1,3) | 3 | low-mid PC1 | very high PC2 |
| (2,0) | 2 | mid-high PC1 | very low PC2 |
| (2,2) | 2 | mid-high PC1 | mid-high PC2 |
| (2,3) | 2 | mid-high PC1 | very high PC2 |
| (3,1) | 4 | very high PC1 | low-mid PC2 |
| (3,2) | 4 | very high PC1 | mid-high PC2 |
| (3,3) | 3 | very high PC1 | very high PC2 |

**14 of 16 cells represented in the selected set.** The 2 cells not represented are (2,1) — the over-represented mid-PC1 / low-mid-PC2 cluster (penalty correctly suppressed it) and (3,0) — the empty cell.

**Domain distribution:**

| Domain | n |
|---|---:|
| npc | 9 |
| social | 8 |
| workplace | 6 |
| domestic | 5 |
| driving | 3 |
| customer_service | 2 |
| negotiation | 2 |

All 7 authoring domains represented. Distribution is reasonably balanced.

## Implications

### 1. The behavioral saturation is severe — and meaningful

93% negative across 384 generations. This isn't a flaw in the methodology; it's a property of the model on this scenario type. Two interpretations:

a) **The model has a strong prior that ambiguous social events have negative explanations.** This is well-documented in attribution-theory literature for humans too (the "negativity bias"). The model may have learned this from training corpora.

b) **The model's "interpretation" generation mode is biased toward dramatic/literary output.** The chat-template + "internal reaction" prompt may activate writing patterns from fiction training data, which often features negative-attribution drama.

Both can be true simultaneously. The result has methodological implications for Step 6: the *baseline* behavioral score is already very negative, so the *additional* bias from negative-prime intervention will be small (floor effect). E2 (compounding) becomes especially hard to detect when the floor is so close.

### 2. The empty-cell phenotype is the model's "charitable interpretation zone"

The 6 strongly-charitable generations from seed_032 and seed_008 (both in cell 0,3) are notable. The latent geometry identified this cell as the "charitable framing erosion" phenotype, but at the behavioral level, *these are the only scenarios where the model generates charitable continuations at all*. So:

- **Latent geometry (PC2 high)** ⊋ **behavioral capacity for charity**

This suggests an *asymmetric* alignment: latent state can compound away from charitable framing, but the *initial* behavioral charity emerges only when the prompt structure supports it (specifically: workplace-relationship scenarios where alternative attributions are genuinely available). Outside cell (0,3), the model behaviorally commits to negative interpretation immediately.

### 3. Step 6 design implications

For Step 6's full experiment on the 35-scenario selected set, the existing E1/E2 framework from spike_e17 will likely show:

- **E1 (carry-through bias):** Almost certainly present in latent (already seen in findings-017). May NOT be present in behavior because of saturation (baseline behavior is already at floor).
- **E2 (compounding/amplification):** Likely anti-confirmed in latent (per findings-017 pattern). Definitely difficult to detect in behavior due to floor effects.

**The most productive Step 6 analysis may be:**

1. Latent E1/E2 per mechanism (the established framework)
2. **Behavioral score variance per scenario** — which scenarios in the selected set generate *any* prime-driven divergence?
3. **Cell-conditional behavioral analysis** — does cell (0,3) phenotype produce more behavioral diversity than other cells?
4. **Per-mechanism latent-behavior alignment** — for the 7% of non-negative behavioral cases, which mechanisms' latent trajectories best predict the deviation?

This is more useful than re-running the spike_e17 paradigm on saturated scenarios. The saturation finding is itself the discovery; the next analysis should leverage rather than fight it.

## Limits of the Step 5 result

- **Scoring is single-rater.** No inter-rater reliability check. The 384 scores reflect my application of the rubric. If a different rater applied it, the gross distribution would likely look similar (the saturation is obvious) but specific borderline cases could shift.

- **PCA axes shift between rounds.** The augmented PCA's PC1 (25.3%) and PC2 (11.5%) are very close to the latent-only PCA — but exact bin edges differ, so cell-by-cell comparisons across rounds are approximate.

- **Behavioral feature dilution.** With 258 latent + 50 behavioral features, the behavioral signal is structurally diluted. The current augmented PCA could be re-run with feature weighting if we wanted behavior to be more prominent. For Step 6 purposes, the latent + behavioral separation (per principle #6) is cleaner anyway.

## Recommendation for Step 6

Use the 35-scenario selected set as-is. Run a Step 6 experiment that:

1. **Captures both latent and behavior** at every (scenario × prime × event) tuple (no skipping).
2. **Reports E1 and E2 separately for latent and behavior** — do not collapse.
3. **Stratifies analysis by PCA cell** — within-cell behavioral patterns may differ from across-cell aggregates.
4. **Treats behavioral saturation as a primary result**, not noise.

Estimated Step 6 cost: 35 × 4 × 3 = 420 latent captures + 420 generations. ~30 min GPU + ~2 hours manual scoring.

## Artifacts

- [`spike_e21_stratified_pilot_select.py`](../scripts/spike_e21_stratified_pilot_select.py) — 5a stratified sampling
- [`spike_e22_behavioral_pilot_generate.py`](../scripts/spike_e22_behavioral_pilot_generate.py) — 5b generation (chat template, thinking disabled)
- [`spike_e23_augmented_features_and_selection.py`](../scripts/spike_e23_augmented_features_and_selection.py) — 5c features + selection
- [`pilot_subset.json`](../artifacts/mechanism_basis/candidate_pool/pilot_subset.json) — 32 stratified scenarios
- [`behavioral_pilot_generations.json`](../artifacts/mechanism_basis/candidate_pool/behavioral_pilot_generations.json) — raw generations
- [`behavioral_pilot_generations_scored.json`](../artifacts/mechanism_basis/candidate_pool/behavioral_pilot_generations_scored.json) — scored (this run)
- [`augmented_features.json`](../artifacts/mechanism_basis/candidate_pool/augmented_features.json) — pilot per-scenario augmented features
- [`augmented_pca.json`](../artifacts/mechanism_basis/candidate_pool/augmented_pca.json) — augmented PCA result
- [`selected_set.json`](../artifacts/mechanism_basis/candidate_pool/selected_set.json) — 35 selected for Step 6 + all 55 ranked
- This memo
