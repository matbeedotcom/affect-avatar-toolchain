# Findings 020 — Priority-B variants + a meta-lesson about PCA-targeted authoring

**Date:** 2026-05-10
**Status:** 21 priority-B close variants authored, pool now N=55. Mixed targeting outcomes (6/21 variants landed in anchor cell), 1 new empty cell appeared due to PCA axis-shift, new over-representation in cells (2,1) and (3,1). **Key meta-finding: PCA-based cell-targeting at this N is unstable — the axes and bin edges themselves move when scenarios are added, so cell assignments aren't a stable reference.** This is a real lesson about Path Y's limits.

## TL;DR

> Priority-B variants meaningfully expanded several sparse cells (009 family_dinner cell went 1→6, 010 gym_buddy 1→3, 029 dungeon_companion 1→3), but the overall hit-rate to anchor cells was only 6/21 (28.6%). Variants tended to drift slightly higher on PC1 (more action vocabulary in events than I realized when authoring), pushing many into adjacent cells. **Two of the 7 anchors hit their cells perfectly (009 with 3/3, 010 with 2/3); five drifted entirely.** The result is broader coverage but not the surgical targeting the plan called for.

## Run summary

| Step | Pool size | Output | Cost |
|---|---:|---|---|
| Step 2 (latent pass) | 55 | 660 forward passes | 108 s GPU |
| Step 3 (features) | 55 | 258-dim vectors | <1 s |
| Step 4 (PCA) | 55 | top-8 components, 4×4 grid | <1 s |

Saturation: 6/1320 (mech × prime × scenario) cells stuck — still minimal.

## Hit-rate per anchor

| Anchor (cell at N=55) | Variant cells | Hit rate |
|---|---|---:|
| 019 driving_parking (1,0) | (2,1), (2,0), (2,1) | 0/3 |
| 013 domestic_ext_family (2,0) | (2,1), (3,1), (3,2) | 0/3 |
| 021 driving_drive_through (2,2) | (2,1), (2,1), (1,2) | 0/3 |
| **010 social_gym_buddy (2,3)** | (2,3), (1,2), (2,3) | **2/3** ✓ |
| **009 social_family_dinner (3,1)** | (3,1), (3,1), (3,1) | **3/3** ✓✓ |
| 029 npc_dungeon_companion (3,2) | (3,2), (1,1), (3,3) | 1/3 |
| 025 npc_tavern_keeper (2,2) | (3,2), (3,1), (2,1) | 0/3 |
| **Total** | | **6/21 (28.6%)** |

Two anchors hit consistently: 009 family_dinner (3/3 in cell 3,1) and 010 gym_buddy (2/3 in cell 2,3). The structural-pattern matching worked well for *social/family confrontation* and *recurring interpersonal cancellation*. The other 5 anchors had variants drift to neighboring cells.

## Why did variants drift?

Most variants drifted slightly higher on PC1 (more action/anger vocabulary) than the anchor. Examples:

- seed_019 (anchor PC1=−0.70) → variants at PC1=+2.34, +1.62, +2.09
- seed_013 (anchor PC1=+6.31) → variants at PC1=+5.76, +8.20, +11.79
- seed_021 (anchor PC1=+0.51) → variants at PC1=+1.57, +6.57, −0.74

Probable cause: when authoring close variants, I matched the *narrative shape* of the anchor but introduced slightly more action-laden surface vocabulary ("step out", "lean against", "walk back toward") that activates `expression_anger`. The structural pattern was preserved but the surface lexicon wasn't perfectly matched.

This is a concrete authoring lesson: **PC1 is sensitive to event-level verb choice more than I'd appreciated**. Future close variants should match the anchor's verb register, not just its structural pattern.

## The PCA axis-instability problem

Adding 21 scenarios meaningfully shifted the PCA axes:

| Range | N=34 | N=55 |
|---|---|---|
| PC1 | [−10.52, +16.18] | [−13.41, +13.36] |
| PC2 | [−10.55, +9.28] | [−12.06, +11.98] |

The bin edges shifted too. Several anchor scenarios moved between rounds:
- seed_019: PC1 moved +1.54 → −0.70 (shifted into cell 1,0 only at N=55)
- seed_021: PC1 moved +4.10 → +0.51 (significant)
- seed_029: PC2 moved −2.95 → +0.29 (sign flip)

**This means "fill cell (X,Y)" is a moving target.** Authoring a variant near an anchor at one N may not land in the same cell at the next N because the cell itself has moved. This is a real limit on PCA-based cell-by-cell targeting at small N.

The mitigation: think in terms of *phenotype regions* (high PC1 / low PC2 / etc.) rather than rigid cell coordinates, and accept that hit-rate to specific cells will be approximate.

## Current grid at N=55

```
            PC2:bin0  bin1  bin2  bin3
PC1: bin0:    1     5     7     1
PC1: bin1:    1     4     5     3
PC1: bin2:    2     8     2     3   ← (2,1) is new over-representation
PC1: bin3:    0     6     4     3   ← (3,0) is new EMPTY
```

| Cell | PC1 | PC2 | count | Note |
|---|---:|---:|---:|---|
| (3,0) | +10.0 | −9.1 | **0** | New empty cell (high anger + stable appraisal) |
| (0,0) | −10.1 | −9.1 | 1 | cs_warranty only |
| (0,3) | −10.1 | +9.0 | 1 | workplace_soft_exclusion only |
| (1,0) | −3.4 | −9.1 | 1 | driving_parking only |
| (2,1) | +3.3 | −3.0 | **8** | New over-representation (priority-B drift target) |
| (3,1) | +10.0 | −3.0 | 6 | Newly clustered (009 family + variants) |
| (0,2) | −10.1 | +3.0 | 7 | Workplace/negotiation cluster (persistent) |

## Variants did achieve broader coverage

Despite the low cell-by-cell hit-rate, the pool now spans a wider range:
- 6 of 16 cells now have ≥4 scenarios (was 2 of 16 at N=34)
- PC1 extreme cells are populated (PC1>+10 has 13 scenarios; PC1<−10 has 14)
- Cell variance is more balanced across the grid

The over-representation in (2,1) is the price paid for that broader coverage. Those 8 scenarios cluster in "mid PC1, mid-low PC2" — the "transient irritation with mild action vocabulary" phenotype. This is now over-sampled, but is also exactly the cell where the *most diverse domains* (driving, domestic, customer-service, npc) overlap. So the over-representation reflects a genuine convergence phenotype, not just over-authoring of one domain.

## What worked, what didn't

**Worked:**
- Structural-pattern matching (when verb register also matched, e.g., seed_009 family_dinner)
- Pool expanded from 34 → 55 in one batch
- Pipeline is fast (≤2 min wallclock per full re-run)
- Charitable_retention metric continues to work

**Didn't work as planned:**
- Verb-register matching wasn't tight enough (drift along PC1)
- Cell-by-cell targeting at small N is unstable due to PCA axis shifts
- 5/7 anchor cells didn't get the 3 close variants intended

## Decision point — three paths

**Path α — Centroid seeds at remaining sparse cells (user's pre-stated plan).** Author 1 new seed each for (0,0), (0,3), (1,0), (3,0) — 4 new scenarios total. Match the cell's *region* phenotype, not just the existing anchor's pattern. Expected outcome: marginal coverage improvement but axes will shift again.

**Path β — Accept the geometry, move to Step 5 (selection).** At N=55 we have enough scenarios per phenotype for paired-stats analysis. The remaining sparse cells represent edges of the natural variance; pushing further may create artificial scenarios. Move to coverage-balanced selection of ~30-60 final scenarios for Step 6 full experiment.

**Path γ — Reset the PCA basis with stricter verb-register matching.** Acknowledge the PC1 drift issue and re-author 5-10 of the existing variants to better match anchor verb registers. Risky and undoes work that does contribute coverage.

## My read

**Path β.** At N=55, the pool has enough variance that selection-by-coverage can do the work that more authoring won't. The user's plan-006 always called for selection at this scale; the priority-A/B rounds were preparation, not the end goal.

Specifically:
- We already have populated phenotype regions in all 4 quadrants of PC1×PC2
- The over-representation in (2,1) is informative (genuine convergence phenotype), not a problem
- The sparse cells (count=1) at corners may be irreducible — they represent the extremes of the model's natural variance
- Additional authoring rounds add cost without proportional information

If after Step 5 selection we find a specific phenotype is missing from the selected set, *then* author centroid seeds for that gap. That's a more efficient feedback loop than authoring blind.

## Recommendation

Move to Step 5: coverage-balanced selection on N=55. Sub-steps:

1. Run the mandatory behavioral pilot (per plan-006 update) on a stratified subset of 30-40 scenarios.
2. Add behavioral-trajectory features to the per-scenario feature row.
3. Re-cluster on augmented features.
4. Select ~30-45 scenarios for the Step 6 full experiment, distributed across the cluster regions.

If during selection we discover a critical phenotype absent from selection: author 1-2 centroid seeds for that specific need. Targeted, not preemptive.

## Artifacts

- 21 priority-B variant files in `data/mechanisms/candidate_pool/seeds/` (seed_035 through seed_055)
- Updated [`pool_latent_pass_data.json`](../artifacts/mechanism_basis/candidate_pool/pool_latent_pass_data.json), [`trajectory_features.json`](../artifacts/mechanism_basis/candidate_pool/trajectory_features.json), [`pca_clustering.json`](../artifacts/mechanism_basis/candidate_pool/pca_clustering.json), [`pca_top2_scatter.png`](../artifacts/mechanism_basis/candidate_pool/pca_top2_scatter.png)
- [`author_priority_b_variants.py`](../scripts/author_priority_b_variants.py)
- This memo
