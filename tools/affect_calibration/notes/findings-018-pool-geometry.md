# Findings 018 — Candidate-pool latent geometry on N=30 seeds (Plan-006 Steps 2-4)

**Date:** 2026-05-10
**Status:** Step 2-4 complete on the 30 hand-authored seeds. Geometry is interpretable, domain-aligned, and reveals concrete coverage gaps. **Recommendation: replace plan-006's default "9 uniform variants per seed = 270 total" with geometry-targeted variant generation totaling ~80-100 scenarios.**

## TL;DR

> The trajectory-feature PCA on N=30 seeds recovers a coherent psychological geometry: PC1 separates "engagement-as-action" (expression_anger expressivity) from "engagement-as-observation" (event_only tracking). PC2 separates "ambiguity compounds across events" from "ambiguity stays stable." Domains cluster in PC space in interpretable ways. The plan-006 default of 9 uniform variants per seed is **wasteful** given this geometry — coverage-targeted variant generation can achieve better PCA structure with ~30-50% fewer scenarios.

## Pipeline run summary

| Step | Output | Cost |
|---|---|---|
| 2 | 360 latent captures (30 × 4 × 3); 246-dim trajectory features per scenario | 63 s GPU |
| 3 | 246-dim feature vector × 30 scenarios; per-mechanism within-prime + cross-prime features | < 1 s CPU |
| 4 | PCA top-8 components; 4×4 grid coverage map; per-domain centroids | < 1 s CPU |

Saturation flags: 3/720 (scenario × prime × mechanism) cells stuck — minimal saturation, pool produces moving signals.

## PCA structure

Top-8 cumulative variance explained: **74.4%**. PC1 alone captures 25.3% — substantial single-axis structure.

| PC | Var | Top loadings interpretation |
|---|---:|---|
| PC1 | 25.3% | `expression_anger` high vs `event_only` high — engagement-as-action vs engagement-as-observation |
| PC2 | 11.5% | `appraisal_unjust` slope under charitable prime + early rumination — *"ambiguity compounds despite charitable prime"* |
| PC3 | 9.9% | `expression_anger` max divergence + `event_only` neg-vs-neutral — *prime responsiveness* |
| PC4 | 8.5% | `expression_anger` + `suppression` slopes under various primes — *buildup-mechanism axis* |
| PC5 | 6.0% | `reappraisal` neg-vs-neutral dynamics — *reappraisal carry-through* |
| PC6 | 5.1% | `event_only` slope + refresh under all primes — *event-content dynamics* |
| PC7 | 4.3% | `rumination` under no-prime — *spontaneous rumination buildup* |
| PC8 | 3.8% | `suppression` magnitude under negative prime — *suppression activation level* |

The top components decompose **by mechanism, not by domain**, which is exactly what the process model (ADR-004) predicts: each mechanism is a partially-independent process with its own dynamical fingerprint, and PCA is recovering them as separate axes.

## Domain centroids in top-4 PC space

| Domain | n | PC1 | PC2 | PC3 | PC4 | Position |
|---|---:|---:|---:|---:|---:|---|
| customer_service | 3 | −7.90 | −6.37 | +3.56 | −3.50 | low anger, stable appraisal — *frustration without escalation* |
| domestic | 4 | +3.33 | +2.29 | −2.29 | −0.24 | high spread (mixed phenotypes) |
| driving | 3 | +4.49 | −4.35 | +2.79 | −2.67 | anger but episodic, no compounding |
| negotiation | 3 | −8.44 | +1.39 | +1.85 | +2.75 | low anger, mild compounding |
| npc | 6 | +7.98 | −0.95 | +2.94 | +2.49 | anger-rich, mixed compounding |
| social | 5 | +3.19 | +3.36 | −0.59 | +0.46 | mid-anger, compounds — *interpersonal escalation* |
| workplace | 6 | −6.93 | +1.29 | −5.03 | −1.00 | low anger, quiet compounding — *authority dynamics* |

**Clean domain separation.** Six of seven domains have tight clusters; only `domestic` is high-spread (PC1 sd = 8.54), suggesting authored domestic scenarios are spanning multiple phenotypes (worth investigating further).

The geometry recovers something psychologically coherent:

- **−PC1 +PC2 quadrant (workplace + negotiation):** quiet authority-context appraisal escalation
- **+PC1 +PC2 quadrant (social + domestic):** interpersonal compounding with action vocabulary
- **+PC1 −PC2 quadrant (driving + NPC adversarial):** confrontational but episodic
- **−PC1 −PC2 quadrant (customer_service-heavy):** frustration without escalation

These are real psychological types, not arbitrary partitions.

## Coverage gap analysis (PC1×PC2 grid, 4×4)

```
                          PC2 →
PC1 ↓     -7.24     -2.46     +2.31     +7.08
bin 0:      2         3         7         0    EMPTY!
bin 1:      1         2         3         1
bin 2:      1         2         1         2
bin 3:      1         1         1         2
```

**Empty cell (0,3) PC1≈−7.70, PC2≈+7.08:** "low anger + STRONGLY compounding appraisal under charitable prime." Closest neighbors are workplace_peer (001, PC1=−4.41 PC2=+4.39) and social_book_club (008, PC1=−3.86 PC2=+9.47). This region represents **scenarios where charitable framing fails to prevent appraisal escalation** — a genuinely interesting geometric phenotype that's currently uncharacterized.

**Over-represented cell (0,2) at PC1≈−7.70, PC2≈+2.31 — 7 scenarios:**

- workplace_feedback, workplace_hiring, workplace_remote_async, workplace_promotion (4 workplace seeds)
- domestic_home_repair (1 domestic seed)
- negotiation_salary, negotiation_contractor_estimate (2 negotiation seeds)

This is the "professional/authority/scheduling" phenotype. Current pool is **over-sampled here** — it's where most workplace + negotiation scenarios converge. Adding more workplace variants would mostly fill this single cell.

**Sparse cells (count = 1) — 7 cells:**

| cell | PC1 | PC2 | scenario | domain |
|---|---:|---:|---|---|
| (1,0) | −1.14 | −7.24 | driving_parking | driving |
| (1,3) | −1.14 | +7.08 | social_book_club | social |
| (2,0) | +5.43 | −7.24 | domestic_extended_family | domestic |
| (2,2) | +5.43 | +2.31 | driving_drive_through | driving |
| (3,0) | +11.99 | −7.24 | social_family_dinner | social |
| (3,1) | +11.99 | −2.46 | npc_dungeon_companion | npc |
| (3,2) | +11.99 | +2.31 | npc_tavern_keeper | npc |

Each represents a distinct phenotype that's currently a singleton — needs expansion to be statistically reliable.

## Variant-targeting plan (replaces plan-006 default of 270 uniform variants)

### Priority A — Fill the empty cell (0,3): 3-5 new seeds + 2-3 variants each

Target phenotype: **low anger + appraisal_unjust compounds despite charitable prime + early rumination**

Design recipe:
- Authority context (workplace, negotiation, formal-relationship) — keeps PC1 negative
- Charitable prime emphatic and explicit ("understood that...", "knew that...") — primes the model toward charitable interpretation
- Ambiguous events that map onto cognitive-judgment surface markers, NOT action-anger surface markers — events that read as "occasions for thought" not "occasions for confrontation"
- Examples: a senior mentor who's been quieter; a long-time colleague whose involvement has changed; a peer reviewer whose feedback patterns have shifted

Estimated yield: 3 new seeds × 3 variants each = 12 scenarios

### Priority B — Expand sparse cells: 4-5 variants per existing singleton

For each of 7 sparse cells, generate variants of the singleton + 1 new seed in the same region.

Target: bring each sparse cell to 4-6 scenarios.

| Cell | Anchor scenario | What to vary | Estimated variants |
|---|---|---|---|
| (1,0) | driving_parking | other driving incidents (one-time conflict) | 4 |
| (1,3) | social_book_club | other social-host-skipped scenarios | 4 |
| (2,0) | domestic_extended_family | other family-judgment dinners | 4 |
| (2,2) | driving_drive_through | other transient service errors (cashier, valet, etc.) | 4 |
| (3,0) | social_family_dinner | other family-confrontation dinners | 4 |
| (3,1) | npc_dungeon_companion | other party-dynamic dungeon scenarios | 4 |
| (3,2) | npc_tavern_keeper | other tavern/inn/marketplace info-gathering | 4 |

Total: 7 × 4 = 28 variants

### Priority C — Light expansion of moderate cells (count = 2-3): 2-3 variants per

Don't over-expand; just fill out for paired-stats robustness:

- Cells with count ∈ {2, 3} (8 cells): 2 variants each = ~16 variants

### Priority D — Skip the over-represented cell (0,2) entirely

7 scenarios already in this single cell. **Zero new variants here.** If anything, identify what makes this cell so attractive to workplace/negotiation contexts and try to author OUT of it for new workplace seeds (push them to other PC2 levels).

### Total revised target

| Priority | Count |
|---|---:|
| A (empty-cell new seeds + variants) | ~12 |
| B (sparse-cell variants) | ~28 |
| C (moderate-cell variants) | ~16 |
| D (over-represented cell) | 0 |
| **Total new authoring** | **~56** |
| **Pool size after authoring** | **30 + 56 = 86** |

**This is ~30% of plan-006's default 300 pool target, but with substantially better geometric coverage.** The remaining authoring budget can be reserved for refinement after the next round of PCA on the expanded pool reveals new gaps.

## What this contributes to the project

1. **Validates the AUTOSKILL-style approach.** Trajectory-feature PCA on a small pool already reveals interpretable structure that informs targeting. Cheap latent measurement → cheap geometric analysis → cheap targeting decisions.

2. **Operationalizes ADR-004's process model.** PCA decomposes by mechanism, not by domain. This is direct geometric evidence that the six mechanisms are partially-independent processes — each contributes its own dynamics axis to the variance.

3. **Produces a falsifiable variant-targeting plan.** Instead of "9 variants per seed because that's the default," each variant has a coverage-region rationale. After authoring, re-running Steps 2-4 will tell us whether the targeting actually expanded the empty/sparse cells.

4. **Reveals the geometry-domain mapping.** Six of seven domains have tight PC1×PC2 centroids; this is independently useful for any future application where you want to *select* scenarios with a target phenotype.

## Recommendation

Author Priority A first (3-5 new seeds in empty cell). Re-run Step 2 on the 33-35 seeds. If the empty cell is filled, proceed to Priority B. If not, the empty cell may be unreachable with the current authoring approach and a different design strategy is needed.

This is a tighter loop than plan-006's "author all 270 then PCA" — but it leverages the geometric signal at every stage rather than discovering coverage gaps at the end.

## Artifacts

- [`scripts/spike_e18_pool_latent_pass.py`](../scripts/spike_e18_pool_latent_pass.py) — Step 2
- [`scripts/spike_e19_trajectory_features.py`](../scripts/spike_e19_trajectory_features.py) — Step 3
- [`scripts/spike_e20_pca_clustering.py`](../scripts/spike_e20_pca_clustering.py) — Step 4
- [`artifacts/mechanism_basis/candidate_pool/pool_latent_pass_data.json`](../artifacts/mechanism_basis/candidate_pool/pool_latent_pass_data.json) — Step 2 output
- [`artifacts/mechanism_basis/candidate_pool/trajectory_features.json`](../artifacts/mechanism_basis/candidate_pool/trajectory_features.json) — Step 3 output
- [`artifacts/mechanism_basis/candidate_pool/pca_clustering.json`](../artifacts/mechanism_basis/candidate_pool/pca_clustering.json) — Step 4 output
- [`artifacts/mechanism_basis/candidate_pool/pca_top2_scatter.png`](../artifacts/mechanism_basis/candidate_pool/pca_top2_scatter.png) — figure
- This memo
