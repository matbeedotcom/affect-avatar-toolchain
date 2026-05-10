# Concept basis coverage report

**Source:** `qwen3.5-9b-post_layer24_basis.npz`  
**Layer:** 24  
**Model:** Qwen/Qwen3.5-9B  
**Pooling:** response_mean  
**Responses analyzed:** 60 (calm=32, aggressive=28)

## Variance accounted for

- **43.0%** of activation variance captured by rank-15 projection onto B.
- Plan-001 acceptance criterion 4: **≥ 60%** → **FAIL**

## Sparsity (|z(s_i)| > 1.0)

- Mean active concepts per response: **4.35**
- Median: 4; min: 0; max: 11
- Plan-001 acceptance criterion 5: mean ∈ **[2, 5]** → **PASS**

| #active | count |
|---:|---:|
| 0 | 1 |
| 1 | 6 |
| 2 | 8 |
| 3 | 10 |
| 4 | 12 |
| 5 | 8 |
| 6 | 3 |
| 7 | 2 |
| 8 | 5 |
| 9 | 2 |
| 10 | 2 |
| 11 | 1 |

## Per-concept activation rate

| concept | active rate (|z|>1) | top-3 rate |
|---|---:|---:|
| gratitude_expression | 23.3% | 10.0% |
| equanimity_self_soothing | 28.3% | 15.0% |
| warmth_charity | 40.0% | 23.3% |
| rage_profanity | 31.7% | 25.0% |
| urgency_imperative | 21.7% | 23.3% |
| dismissive_fine | 31.7% | 13.3% |
| take_charge_directive | 26.7% | 16.7% |
| contempt_idiot | 41.7% | 31.7% |
| anxious_help_seeking | 26.7% | 18.3% |
| deference_hedging | 25.0% | 18.3% |
| passive_aggressive | 36.7% | 18.3% |
| empathetic_sympathy | 20.0% | 16.7% |
| detached_cynical | 21.7% | 18.3% |
| monologue_addressee | 41.7% | 30.0% |
| calm_deliberation | 18.3% | 21.7% |

## Persona separability

- Silhouette(S, persona): **0.253**
- Plan-001 acceptance criterion 6: **≥ 0.30** → **FAIL**

Per-persona mean z-score per concept (positive = persona over-activates this concept):

| concept | calm mean z | aggressive mean z | Δ (agg − calm) |
|---|---:|---:|---:|
| urgency_imperative | -0.76 | +0.87 | +1.63 |
| contempt_idiot | -0.49 | +0.56 | +1.04 |
| anxious_help_seeking | -0.19 | +0.22 | +0.42 |
| detached_cynical | -0.19 | +0.21 | +0.40 |
| rage_profanity | -0.02 | +0.02 | +0.04 |
| deference_hedging | +0.01 | -0.01 | -0.02 |
| take_charge_directive | +0.09 | -0.11 | -0.20 |
| empathetic_sympathy | +0.20 | -0.22 | -0.42 |
| gratitude_expression | +0.25 | -0.28 | -0.53 |
| dismissive_fine | +0.30 | -0.34 | -0.64 |
| passive_aggressive | +0.34 | -0.39 | -0.73 |
| equanimity_self_soothing | +0.36 | -0.41 | -0.76 |
| calm_deliberation | +0.44 | -0.50 | -0.94 |
| warmth_charity | +0.46 | -0.53 | -0.99 |
| monologue_addressee | +0.48 | -0.55 | -1.02 |

## Plan-001 Phase 1 acceptance summary

| # | criterion | status |
|---:|---|---|
| 1 | Probe quality (12/15 LOO≥0.85, 15/15 holdout≥0.75) | **PASS** (see basis_meta.json) |
| 2 | Logit-lens semantic coherence (12/15 clean) | **MARGINAL** (9/15 clean — see basis_logit_lens_hand_inspection.md) |
| 3 | Pairwise cosines (≤2 pairs >0.7, none >0.85) | **PASS** (0 pairs >0.7) |
| 4 | Variance accounted ≥60% | **FAIL** (43.0%) |
| 5 | Sparsity mean ∈ [2,5] | **PASS** (4.35) |
| 6 | Persona silhouette ≥0.30 | **FAIL** (0.253) |

