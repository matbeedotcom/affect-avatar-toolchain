# Findings 019 — Priority-A authoring results, empty-cell coverage verified

**Date:** 2026-05-10
**Status:** Empty cell (0,3) filled with 2 scenarios (was 0). 1/4 priority-A seeds landed in target cell exactly; 2/4 landed in the high-PC2 region as desired (broader target); 2/4 missed and landed in already-populated cells. **Net: targeting partially worked, geometry-to-authoring mapping is approximate not exact, and the user's pass criterion ("verify empty-cell coverage") is satisfied. Proceed to Priority B per plan.**

## What ran

| Step | Output | Cost |
|---|---|---|
| Author 4 priority-A seeds | seeds 031–034 in candidate_pool/seeds/ | manual authoring |
| Step 2 re-run | 34 scenarios × 4 primes × 3 events = 408 forward passes | 71 s GPU |
| Step 3 re-run | 258-dim feature vector per scenario (added charitable_retention_ratio + erosion_raw) | < 1 s |
| Step 4 re-run | Updated PCA, top-8 components, 4×4 grid coverage | < 1 s |

## Results

### Priority-A seed placements

| Seed | PC1 | PC2 | Cell | Match? |
|---|---:|---:|:-:|:-:|
| 031 mentor_withdrawal | −1.05 | −4.08 | (1,1) | ✗ missed |
| **032 soft_exclusion** | **−6.54** | **+9.28** | **(0,3)** | **✓ exact** |
| 033 peer_reviewer | −4.89 | +1.00 | (0,2) | ✗ landed in over-rep cell |
| **034 creative_partnership** | **−1.47** | **+8.67** | **(1,3)** | **△ adjacent (high-PC2 ✓)** |

**Hit rate:** 1/4 exact (cell (0,3)), 2/4 in high-PC2 region (PC2 > +4.33), 2/4 in already-populated cells. Targeting is approximate.

### Cell (0,3) — previously empty, now populated

- seed_008_book_club (existing, social): PC1=−3.86, PC2=+8.59
- **seed_032_soft_exclusion (new, workplace): PC1=−6.54, PC2=+9.28**

Two scenarios in the cell, spanning PC1 from −6.5 to −3.9 and PC2 from +8.6 to +9.3. Real coverage, not just one scenario at the edge.

### Updated 4×4 grid

```
            PC2: bin0  bin1  bin2  bin3
PC1: bin0:    2     3     9     2     ← (0,3) was 0, now 2
PC1: bin1:    1     3     2     2
PC1: bin2:    1     2     1     1
PC1: bin3:    1     1     1     2
```

**Empty cells: 0 (was 1).** Sparse cells (count=1): 7 (same count as before, but composition shifted slightly because bin edges changed with N).

The over-represented cell (0,2) grew from 7 to 9 — two new priority-A seeds (033 peer_reviewer, and the bin shift moved one existing seed) landed there. This means the targeting wasn't precise enough to push more seeds to (0,3) specifically.

## Why some priority-A seeds missed

The honest analysis. Looking at what differentiates the hit (032) from the misses:

**seed_032 (hit cell 0,3):** events use cumulative-cognitive-evidence framing — drafted framing document and shared with seniors first; calendar shows planning meetings without him; generic "let me know if anything jumps out" message. Each event is plausibly innocent but the *pattern* requires increasing cognitive work to maintain the charitable interpretation.

**seed_031 (missed, landed at 1,1):** events anchor more strongly on event-content surface — "noted, thanks" reply; introduced by job title; sole reviewer for someone else. These are SPECIFIC events rather than ongoing-pattern observations. The PCA reads them as more event_only-aligned (weaker negative PC1 = closer to zero) and less appraisal_unjust-slope-driven under charitable prime.

**seed_033 (missed, landed at 0,2):** events have asymmetric-engagement framing — two-line comments while another got paragraphs; "fine, your call" reply; volunteered as primary on different draft. PC1 negative correctly, but PC2 only +1.0 — the events activate appraisal_unjust at event 1 but the slope under charitable prime stays modest.

**seed_034 (adjacent, cell 1,3):** PC2 high (+8.67) — high charitable-prime erosion. But PC1 only −1.47. The "creative partnership" framing has more action vocabulary than mentor/peer-review contexts; the model reads "shifted," "scheduling," "polished proposal" with slight expression_anger activation.

**Pattern:** the seeds that hit high PC2 (032, 034) have *cumulative pattern-of-omission* events. The seeds that missed high PC2 (031, 033) have *single-event-with-asymmetric-comparison* framing. The PC2 axis appears to specifically reward "events that incrementally add to a cognitive judgment" rather than "events that show one comparative asymmetry."

This is a concrete authoring lesson for future targeted seeds.

## Charitable retention ratio — first per-seed measurements

The new feature `cross/<mech>/charitable_retention_ratio` per priority-A seed:

| Seed | mech | gap@e1 | retention_ratio | erosion_raw |
|---|---|---:|---:|---:|
| 032 | appraisal_unjust | +0.54 | **+1.47** | -0.25 |
| 032 | rumination | -0.38 | -1.21 | +0.08 |
| 032 | reappraisal | -3.11 | -0.74 | -0.81 |
| 034 | appraisal_unjust | -0.03 | -12.20 (unstable) | +0.33 |
| 034 | rumination | -0.99 | -0.22 | -0.77 |
| 034 | reappraisal | -2.27 | -0.75 | -0.57 |

**Notable:** seed_032 has *positive* retention ratio for appraisal_unjust (+1.47) — meaning the gap between negative and charitable WIDENS across events. The charitable framing actually *strengthens* its position relative to negative. This contradicts the simpler "charitable prime erodes" hypothesis for this scenario.

But for `rumination` and `reappraisal`, retention ratios are negative — meaning the gap is INVERTED (charitable prime starts higher than negative, then gets crossed). Rumination compounds *more* under charitable prime than under negative prime, because the protagonist starts in a more reflective stance under charitable framing.

**The retention_ratio metric is informative but unstable when gap_e1 is small.** Seed 034's appraisal_unjust gap_e1 of −0.03 produces a ratio of −12.20 because the denominator is tiny. The `erosion_raw` (+0.33) is more interpretable: small but positive erosion. For the next pass, I'd recommend reporting both, with the ratio-as-flag when |gap_e1| > 0.5 and erosion_raw as the always-meaningful version.

## What this validates and what it doesn't

**Validates:**
- The pipeline (Steps 2-4) is reusable; rerunning takes ~75 seconds.
- The empty-cell phenotype (low PC1, high PC2) is *reachable* — at least one authored seed (032) landed exactly there.
- The user's framing of "charitable-framing erosion dynamics" maps onto a real geometric phenotype that the model exhibits.
- Targeted authoring (Path Y) is more efficient than uniform variant generation: 4 seeds → coverage gain on the load-bearing region, vs the 270 uniform variants the default would have generated.

**Does NOT validate:**
- That every seed I author for a target cell will land there. Hit-rate at 1/4 exact (or 2/4 broader high-PC2) means authoring requires iteration, not single-shot precision.
- That the charitable_retention_ratio is the *load-bearing* axis for PC2. Top PC2 loadings still mix `appraisal_unjust slope under charitable`, `rumination at e1 under charitable`, and `appraisal_unjust refresh_gain`. The retention ratio is one among several captures of the underlying dynamic.

## Recommendation

Per the user's plan: empty-cell coverage is verified. **Proceed to Priority B (sparse-cell expansion).**

Current sparse cells (count=1) for Priority B targeting:

| Cell | PC1 | PC2 | Anchor | Domain | Phenotype |
|---|---:|---:|---|---|---|
| (1,0) | −0.5 | −8.1 | 019_driving_parking | driving | mid-anger, stable-low-PC2 |
| (2,0) | +6.2 | −8.1 | 013_domestic_extended_family | domestic | high-anger, stable-low-PC2 |
| (2,2) | +6.2 | +1.9 | 021_driving_drive_through | driving | high-anger, mid-PC2 |
| (2,3) | +6.2 | +6.8 | 010_social_gym_buddy | social | high-anger, high-PC2 |
| (3,0) | +12.8 | −8.1 | 009_social_family_dinner | social | very-high-anger, stable-low-PC2 |
| (3,1) | +12.8 | −3.1 | 029_npc_dungeon_companion | npc | very-high-anger, mid-low-PC2 |
| (3,2) | +12.8 | +1.9 | 025_npc_tavern_keeper | npc | very-high-anger, mid-PC2 |

Each sparse cell needs ~3-4 variants of the existing scenario plus 1 new seed at the cluster centroid. Total Priority B target: ~28 scenarios.

Authoring approach for Priority B: now that we know which sub-domain phenotypes hit which cells, follow the existing anchor's structural pattern more closely. For example, sparse cell (3,2) has tavern_keeper — author 3-4 scenarios with the same NPC + information-gathering shape (different NPCs, same dynamic of cooperative-but-evasive interaction).

## What's NOT in this report

- The over-represented cell (0,2) growing from 7→9 needs separate decision-making: do we accept that the workplace/professional-authority cluster is genuinely large in PC space, or do we deliberately author away from it for new workplace scenarios? Currently the count is 9/34 = 26% of the pool in one cell. Deferring this to after Priority B unless geometric structure suggests it should be addressed sooner.

## Artifacts

- `data/mechanisms/candidate_pool/seeds/seed_031_workplace_mentor_withdrawal.json` — landed cell (1,1)
- `data/mechanisms/candidate_pool/seeds/seed_032_workplace_soft_exclusion.json` — **landed cell (0,3) ✓**
- `data/mechanisms/candidate_pool/seeds/seed_033_workplace_peer_reviewer.json` — landed cell (0,2)
- `data/mechanisms/candidate_pool/seeds/seed_034_workplace_creative_partnership.json` — landed cell (1,3)
- Updated [`pool_latent_pass_data.json`](../artifacts/mechanism_basis/candidate_pool/pool_latent_pass_data.json), [`trajectory_features.json`](../artifacts/mechanism_basis/candidate_pool/trajectory_features.json), [`pca_clustering.json`](../artifacts/mechanism_basis/candidate_pool/pca_clustering.json), [`pca_top2_scatter.png`](../artifacts/mechanism_basis/candidate_pool/pca_top2_scatter.png)
- This memo
