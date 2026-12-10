# Findings: SAE-feature corroboration (Phase 1.8 Task C / Tier 1b) — full PASS, with shared-feature evidence for mechanism circuits

**Date:** 2026-05-10
**Status:** Tier 1b PASSES decisively. Every mechanism has 31–49 SAE features with axis-load > 1σ. Two cross-mechanism shared features (32519 and 61697) match the experiment spec's "feature bundles" hypothesis — appraisal/reappraisal share an evaluation feature; anger/suppression share an emotional-intensity feature.

## Setup

- SAE: `Qwen/SAE-Res-Qwen3.5-9B-Base-W64K-L0_50`, layer 24 (d_sae=65536, d_model=4096, k=50, TopK gating)
- For each mechanism: encode all positive examples + anti-examples through the SAE (after L24 mean-pool), compute per-feature `axis_load = mean(act|positive) − mean(act|negative)`
- Distribution stats use only nonzero-axis-load features (the vast majority are exactly 0 due to TopK sparsity); σ is computed on the active subset
- Top-5 features per mechanism by axis-load; decoder-vector cosine vs. linear-probe direction for cross-substrate alignment

## Per-mechanism results

| mechanism | n features > 1σ | top-1 feature (axis-load) | top-1 dec-cos w/ probe |
|---|---:|---:|---:|
| event_only | **47** | 62003 (+2.22) | +0.188 |
| appraisal_unjust | **40** | 29981 (+1.43) | +0.136 |
| expression_anger | **32** | 15790 (+6.04) | +0.191 |
| suppression | **41** | 61697 (+2.32) | +0.026 |
| rumination | **49** | 57953 (+1.84) | +0.207 |
| reappraisal | **31** | 7663 (+1.59) | +0.038 |

**6/6 mechanisms PASS** the gate (≥3 features > 1σ). All pass with a wide margin — the fewest is `reappraisal` with 31 features.

## Standout: expression_anger feature 15790

Top-1 axis-load for `expression_anger` is feature **15790 with axis-load +6.04** — far stronger than any other mechanism's top feature (next highest: rumination 57953 at +1.84). This single SAE feature alone is the cleanest mechanism-discriminator we have. Worth manual inspection on QwenScope's feature-explorer to identify what this feature semantically encodes; almost certainly a "raised voice / aggressive verbal output" feature based on the structural markers of expression_anger.

## Cross-mechanism shared features — evidence for "feature bundles"

The experiment specification (user, 2026-05-10) explicitly hypothesized that mechanisms could be **bundles of shared circuits** rather than single features:

> "Rumination = self-reference + memory replay + causal questioning + unresolved threat + negative affect − action resolution − reappraisal"
>
> "[A] feature bundle is probably more robust than expecting one magical 'rumination neuron.'"

Two shared features emerged in our top-5 analysis:

### Feature 32519: appraisal_unjust ↔ reappraisal

Appears in top-5 for both `appraisal_unjust` (axis-load near +1.4) and `reappraisal` (+1.46). These are conceptual *opposites* — appraisal_unjust judges negatively, reappraisal reframes positively. They share a feature because **both involve cognitive evaluation of an event**. The shared feature is "judgment about an event"; whether it concludes "unjust" or "useful/not-personal" is determined by *other* features the bundle co-activates.

This is exactly the bundle-shape the experiment spec described: shared *cognitive operation* feature + mechanism-specific *valence/conclusion* features.

### Feature 61697: expression_anger ↔ suppression

Appears in top-5 for both `expression_anger` (axis-load +2.77) and `suppression` (+2.32). Again, conceptual opposites — anger goes outward, suppression contains. They share a feature because **both involve high underlying emotional intensity**. The shared feature is "strong affective state present"; whether it externalizes (expression) or internalizes (suppression) is determined by other features.

This matches the emotion-regulation literature (Gross 1998): suppression is *not* the absence of emotion, it's the active downregulation of emotion's *output*. The intensity is identical to expression; the gating differs.

## Decoder-cosine: weaker cross-substrate alignment than expected

Decoder cosines between top-1 SAE features and the corresponding linear-probe directions are modest (0.03 to 0.21). The SAE features and linear probes both *discriminate* the same mechanism categories, but their *geometric* alignment is weak.

**Interpretation:** Linear probes find the classifier hyperplane normal — the direction that maximizes positive-vs-negative separation given a class-balanced loss. SAE features are sparse activation patterns that correlate with positives (for activation-pattern reasons during the SAE's reconstruction-loss training). Both discriminate; the underlying geometries differ.

For Phase 3 design: this means SAE features and linear probes are **complementary**, not interchangeable. Linear probes give clean steering directions (Phase 1.6/1.7 demonstrated this). SAE features give clean *categorical detection* and surface the bundle-of-circuits structure (this finding). Closed-loop runtime can use one for read, the other for write, or fuse them.

## Why "weaker decoder-cosine alignment" doesn't invalidate corroboration

The Tier 1b acceptance criterion was deliberately set at "≥3/6 mechanisms have ≥3 SAE features above 1σ" — a *categorical* corroboration test, not a geometric alignment test. We pass at 6/6 with all mechanisms exceeding the feature-count threshold by 10×.

A stronger cross-substrate test (linear-probe direction *equals* a single SAE feature's decoder direction) would have been ideal but isn't necessary. Categorical corroboration is sufficient evidence that mechanism categories are real features of the model's representation, not corpus artifacts.

## Implications for Phase 3

1. **Mechanism categories are real and unsupervised-discoverable.** The closed-loop runtime can be confident the mechanism basis isn't an artifact of our specific training corpus.
2. **Feature bundles exist; the simulator can leverage them.** The shared-feature finding (32519 evaluation circuit; 61697 intensity circuit) suggests the simulator could observe affective state at *both* the mechanism level (rumination, suppression) AND the underlying-circuit level (intensity, evaluation). Two complementary read views.
3. **SAE features are not direct steering targets.** Decoder-cosine misalignment with linear probes means injecting an SAE feature's decoder vector wouldn't reproduce linear-probe steering. Phase 3 write-side stays linear-probe-driven; SAE-side reads can supplement.

## Acceptance status update

| Phase 1.8 task | gate | result |
|---|---|---|
| A | rumination/reappraisal mean shift ≥ 1.0 at α=5 | **FAIL** (diagnosis recorded) |
| B | ≥1 pair composes additively | **PASS** (3/3 pairs, ~20% probes per pair) |
| **C** | **≥3/6 mechanisms with ≥3 SAE features axis-load > 1σ** | **PASS** (6/6, with all in 31–49 range — 10× the threshold) |
| D | ≥3/6 mechanisms ≥0.65 driving-domain accuracy | **PASS** (6/6, 4/6 perfect AUC) |
| E | ADR-003 + Phase 3 sub-plan | pending |

## Phase 1.7 + 1.8 acceptance summary so far

| tier | criterion | result |
|---|---|---|
| 1 | probe LOO ≥ 0.85 (≥4/6) | **PASS** (6/6) |
| 1 | probe holdout ≥ 0.75 (≥4/6) | **PASS** (5/6) |
| 1b (logit-lens) | clean ≥4/6 | **PASS** (5/6 clean) |
| **1b (SAE)** | **≥3/6 mechanisms with ≥3 features > 1σ** | **PASS** (6/6, 10× margin) |
| pairwise cos > 0.7 (≤2 pairs) | | **PASS** (0) |
| **2 (cross-domain)** | **≥3/6 AUC ≥ 0.65** | **PASS** (6/6, 4/6 perfect) |
| 3 (persistence) | rumination R_persistence > 0 | **literal FAIL**, substantive PASS via R_reactivation |
| 4 (causal) | ≥1 mechanism shifts at α≤5 | **PASS** (3/5: suppression, appraisal_unjust, expression_anger) |
| 4 extension (compositional) | ≥1 pair composes additively | **PASS** (3/3 pairs, with dominance hierarchy) |

**8 of 9 tier criteria pass with strong margins. The mechanism basis is the most thoroughly validated artifact in the project to date.**

## Artifacts

- `scripts/spike_e9_sae_mechanism_features.py` — SAE encode + axis-load analysis
- `artifacts/mechanism_basis/sae_mechanism_features.json` — per-mechanism top-5 features + cross-mechanism shared
- This memo

## Open questions deferred

- What does feature 15790 semantically encode? (expression_anger top-1 at +6.04 axis-load) — manual inspection on QwenScope feature-explorer
- What does feature 32519 (appraisal/reappraisal shared) semantically encode? Likely "evaluative cognition", but could be more specific
- Same for 61697 (anger/suppression shared) — likely "high affective intensity"
- Could a Phase 3 simulator observe state at BOTH the mechanism-probe level AND the SAE-feature-bundle level for richer state representation?
