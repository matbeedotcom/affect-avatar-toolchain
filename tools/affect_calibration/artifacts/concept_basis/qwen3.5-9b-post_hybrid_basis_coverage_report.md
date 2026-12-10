# Concept basis coverage report

**Source:** `qwen3.5-9b-post_hybrid_basis.npz`  
**Layer (default):** 24 (hybrid; overrides: rage_profanity@L28)  
**Model:** Qwen/Qwen3.5-9B  
**Pooling:** response_mean  
**Responses analyzed:** 60 (calm=32, aggressive=28)

## Variance accounted for

- Aggregate (rows-weighted): **38.5%** of activation variance captured.

Per-layer breakdown:

| layer | n_rows | variance accounted |
|---:|---:|---:|
| 24 | 14 | 40.6% |
| 28 | 1 | 8.9% |
- Plan-001 acceptance criterion 4: **≥ 60%** → **FAIL**

## Sparsity (|z(s_i)| > 1.0)

- Mean active concepts per response: **5.30**
- Median: 5; min: 0; max: 11
- Plan-001 acceptance criterion 5: mean ∈ **[2, 5]** → **FAIL**

| #active | count |
|---:|---:|
| 0 | 1 |
| 1 | 3 |
| 2 | 7 |
| 3 | 4 |
| 4 | 10 |
| 5 | 8 |
| 6 | 9 |
| 7 | 4 |
| 8 | 5 |
| 9 | 5 |
| 10 | 2 |
| 11 | 2 |

## Per-concept activation rate

| concept | active rate (|z|>1) | top-3 rate |
|---|---:|---:|
| gratitude_expression | 21.7% | 13.3% |
| equanimity_self_soothing | 48.3% | 10.0% |
| warmth_charity | 40.0% | 23.3% |
| rage_profanity | 26.7% | 16.7% |
| urgency_imperative | 40.0% | 21.7% |
| dismissive_fine | 36.7% | 13.3% |
| take_charge_directive | 38.3% | 20.0% |
| contempt_idiot | 50.0% | 28.3% |
| anxious_help_seeking | 30.0% | 23.3% |
| deference_hedging | 26.7% | 15.0% |
| passive_aggressive | 31.7% | 33.3% |
| empathetic_sympathy | 38.3% | 13.3% |
| detached_cynical | 23.3% | 16.7% |
| monologue_addressee | 41.7% | 40.0% |
| calm_deliberation | 36.7% | 11.7% |

## Persona separability

- Silhouette(S, persona): **0.567**
- Plan-001 acceptance criterion 6: **≥ 0.30** → **PASS**

Per-persona mean z-score per concept (positive = persona over-activates this concept):

| concept | calm mean z | aggressive mean z | Δ (agg − calm) |
|---|---:|---:|---:|
| urgency_imperative | -0.88 | +1.00 | +1.88 |
| contempt_idiot | -0.85 | +0.97 | +1.83 |
| rage_profanity | -0.73 | +0.83 | +1.55 |
| take_charge_directive | -0.56 | +0.63 | +1.19 |
| anxious_help_seeking | -0.47 | +0.54 | +1.01 |
| deference_hedging | +0.51 | -0.58 | -1.10 |
| passive_aggressive | +0.61 | -0.69 | -1.30 |
| gratitude_expression | +0.64 | -0.73 | -1.37 |
| detached_cynical | +0.64 | -0.73 | -1.37 |
| monologue_addressee | +0.67 | -0.77 | -1.44 |
| empathetic_sympathy | +0.70 | -0.80 | -1.49 |
| dismissive_fine | +0.71 | -0.81 | -1.52 |
| calm_deliberation | +0.79 | -0.90 | -1.70 |
| equanimity_self_soothing | +0.81 | -0.93 | -1.74 |
| warmth_charity | +0.84 | -0.96 | -1.80 |

## Plan-001 Phase 1 acceptance summary

| # | criterion | status |
|---:|---|---|
| 1 | Probe quality (12/15 LOO≥0.85, 15/15 holdout≥0.75) | **PASS** (see basis_meta.json) |
| 2 | Logit-lens semantic coherence (12/15 clean) | **MARGINAL** (9/15 clean — see basis_logit_lens_hand_inspection.md) |
| 3 | Pairwise cosines (≤2 pairs >0.7, none >0.85) | **PASS** (0 pairs >0.7) |
| 4 | Variance accounted ≥60% | **FAIL** (38.5%) |
| 5 | Sparsity mean ∈ [2,5] | **FAIL** (5.30) |
| 6 | Persona silhouette ≥0.30 | **PASS** (0.567) |

