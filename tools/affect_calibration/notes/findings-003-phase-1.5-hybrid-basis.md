# Findings: Phase 1.5 — hybrid-basis experiment + projection bug discovery

**Date:** 2026-05-10
**Status:** Closed. v1 (single-layer L24) basis remains canonical. Hybrid artifacts retained as supporting evidence. ADR-002 updated.

## What we set out to test

ADR-002's iteration path #1: train `rage_profanity` at L28 (where the rage cluster is cleanly separable in domain-probe work, per `findings-002`) while keeping the other 14 concepts at L24. Expectations:

1. **Logit-lens win:** L28 is closer to the unembed; rage_profanity row should read out as actual profanity tokens (`fuck`, `shit`) rather than the Russian wordpieces and code identifiers that L24 produces.
2. **Persona-separation win:** v1's `rage_profanity` row showed Δ=+0.04 between aggressive_late and calm_commuter — meaning the L24 rage probe didn't fire on aggressive responses despite the catalog containing explicit profanity. L28 should fix that.

## What actually happened

### 1. Logit-lens at L28 — confirmed clean (big win)

Top-8 positive tokens for `rage_profanity` row in the hybrid basis:

```
' FUCK', 'fuck', ' fucks', ' fuck', 'Fuck', ' fucking', ' Fuck', 'shit'
```

Compare v1 at L24:

```
'скармли', 'совест', 'ebrit', 'ербу', 'спали', 'BitFields', 'GenerationStrategy', 'нрави'
```

The L24 row was contaminated; the L28 row is textbook. Hybrid logit-lens hand-inspection: 10/15 clean (was 9/15), gate is 12/15.

### 2. Persona separation — *no* meaningful change, BUT a measurement bug surfaced

When I diffed v1 vs hybrid persona-z deltas, hybrid showed `rage_profanity` Δ=+1.55 vs v1's apparent Δ=+0.04. That looks like a 38× improvement.

It's not. It's a projection-method artifact.

The original v1 `spike_e6_basis_coverage.py` computed `S = H @ Bᵀ @ (B Bᵀ)⁻¹`, the least-squares decomposition of H onto the (non-orthogonal) basis B. This *cross-couples* the per-concept activations: when two B rows are correlated, S coordinates compete for the same residual variance, dampening per-concept separations.

When I rewrote the script for hybrid handling, I switched to per-row raw inner product `S[:, i] = H[L_i] · B[i]` — which is the natural "concept i activation" measure and doesn't cross-couple. This is the projection method any downstream consumer would actually use (read out one direction at a time).

**Re-running v1 with the new (raw inner product) projection method:**

| metric | v1 (LSQ proj) | v1 (raw IP) | hybrid (raw IP) |
|---|---:|---:|---:|
| silhouette(personas) | 0.253 | **0.574** | 0.567 |
| rage_profanity Δ | +0.04 | **+1.53** | +1.55 |
| variance accounted | 43.0% | 43.0% | 38.5% |
| mean active concepts | 4.35 | 5.32 | 5.30 |

**v1 was always passing the silhouette gate. The 0.253 reading was a projection artifact.**

`rage_profanity` was always separating personas in v1 — it's just that the LSQ projection was bleeding its signal into correlated concepts (urgency, contempt) and reporting a cross-coupled coefficient near zero.

### 3. v1 vs hybrid behaviorally — essentially tied

For all L24 concepts, v1 and hybrid raw-IP S vectors are bit-identical (same B[i], same H_l24). For `rage_profanity`, hybrid uses L28 instead — Δ moves from +1.53 (v1 L24) to +1.55 (hybrid L28). Within the noise floor of a 60-response corpus.

Silhouette is essentially tied: 0.574 (v1) vs 0.567 (hybrid). The L28 row contributes about the same signal as the L24 row to overall persona discrimination, even though the underlying directions live in different residual subspaces.

## Decision

**Ship v1 (single-layer L24) as canonical.** Reasons:

1. Behavioral discrimination (the load-bearing property for Phase 2/3 downstream) is identical between v1 and hybrid.
2. Hybrid adds complexity: every consumer must handle `layer_per_concept` and capture residuals at multiple layers, doubling forward-pass cost.
3. The logit-lens improvement is real but matters only for *interpreting* the basis via vocabulary projection, not for *using* it as a probe set. We have the hybrid artifacts on disk for that purpose; we don't need to promote it to canonical.
4. The "rage_profanity doesn't separate personas" claim that motivated Phase 1.5 was a measurement bug, not a basis defect. The basis itself was already correct.

## Lessons

1. **Projection method matters — pick the one your downstream actually uses.** LSQ projection is mathematically natural for "decompose h onto B basis" but produces coefficients that cross-couple. If downstream consumers will read one concept at a time (`s_i = h · B[i]`), measure that, not the LSQ version.
2. **Trust but verify gate readings.** v1's silhouette = 0.253 looked plausible (silhouette is hard to reason about a priori), and we accepted it. The Phase 1.5 swap in projection method made the bug obvious only because the v1 silhouette suddenly jumped ~2×. Worth running both projections in parallel for at least the first basis revision to catch this earlier.
3. **A failing gate isn't always a failing system.** v1 originally read 3/6 acceptance criteria pass; under the corrected projection it reads 4/6. Two of the remaining failures (variance gate, sparsity gate) are about gate calibration vs. the realities of a 15-dim discriminative basis on a 4096-dim residual stream — covered in ADR-002's iteration paths section.

## Artifacts

- `artifacts/concept_basis/qwen3.5-9b-post_layer24_basis.{npz,_meta.json}` — v1 canonical
- `artifacts/concept_basis/qwen3.5-9b-post_layer24_basis_coverage_report.md` — re-measured under raw IP projection
- `artifacts/concept_basis/qwen3.5-9b-post_hybrid_basis.{npz,_meta.json}` — hybrid (rage_profanity at L28); supporting evidence, not canonical
- `artifacts/concept_basis/qwen3.5-9b-post_hybrid_basis_logit_lens.json` — clean rage_profanity tokens
- This memo
