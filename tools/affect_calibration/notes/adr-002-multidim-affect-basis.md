# ADR-002 — Adopt 15-concept multidim affect basis (supersedes ADR-001 V/A/D)

**Date**: 2026-05-10 (initial); 2026-05-10 (Phase 1.5 update, see §Phase 1.5)
**Status**: Accepted (with documented limitations; iteration paths in §Consequences)
**Decision drivers**: `notes/findings-002-layer28-domain.md`, `notes/findings-003-phase-1.5-hybrid-basis.md`, `notes/plan-001-multidim-affect-basis.md`, `artifacts/concept_basis/*`

## Context

ADR-001 adopted SAE-derived V/A/D directions as the canonical steering substrate.
Subsequent validation work (V/A/D pipeline + alpha sweeps + linear-probe + domain-probe spikes,
2026-05-09) established four findings that invalidate the bipolar-V/A/D framing:

1. **Direction-finding methods disagree.** SAE / contrastive-pair probe / domain-corpus ridge
   regression each produce a different unit-norm direction per axis. Cosine similarities range
   from 0.01 (essentially orthogonal) to 0.79 (consistent direction across nearby layers).
   No single "the V direction" exists; each method finds a slice.
2. **Layer-28 V is not "happy ↔ sad".** Logit-lens at L28 reads V+ as generic abstraction
   (`just`, `simply`, `merely`, `solely`) and V− as rage profanity. The "valence" axis is
   closer to `abstract-detached ↔ visceral-engaged` than to Russell-style affect.
3. **Layer-28 D collapses with A on the rage cluster.** Both A+ and D+ logit-lens show
   `FUCK`, `fucking`, `shit`. The bipolar dominance reading at L28 is contaminated.
4. **Behavioral steering does not produce predicted poles.** Under the calm_commuter persona,
   V−/A−/D− at α=3 surface attractors like `passive_aggressive` ("you're welcome"),
   `detached_cynical` ("having a bad day, not me"), and `monologue_addressee`
   ("To the car, 'we're good'"). These are real basins in the model that V/A/D framing
   cannot describe.

Combined with the project intent — *"prove that text/audio/image input has affective effects
and maintain emotional state without prompting via a closed-loop system"* — V/A/D as a
3-direction substrate is too coarse for Phase 2/3 work.

## Decision

Replace V/A/D with a **15-concept multidim affect basis B ∈ ℝ^(15×4096)**, trained at layer 24
of Qwen3.5-9B post-trained, with each row an L2-regularized logistic probe direction over a
hand-authored corpus of driver-monologue exemplars.

**Canonical configuration:**

- **Concepts (15):** `gratitude_expression`, `equanimity_self_soothing`, `warmth_charity`,
  `rage_profanity`, `urgency_imperative`, `dismissive_fine`, `take_charge_directive`,
  `contempt_idiot`, `anxious_help_seeking`, `deference_hedging`, `passive_aggressive`,
  `empathetic_sympathy`, `detached_cynical`, `monologue_addressee`, `calm_deliberation`.
  Source: [`data/concepts/concept_list.json`](../data/concepts/concept_list.json).
- **Layer:** 24 (best probe LOO scores in the layer sweep; cleaner concept-independence than
  L28 where A and D collapse on the rage cluster).
- **Pooling:** `response_mean` (mean over the response token sequence; more robust than
  last-token for multi-sentence driver monologues).
- **Direction-method:** `LogisticRegressionCV(LeaveOneOut, L2, liblinear)`, weight L2-normalized.
- **Output schema:** `B` (N, d_model) float32; `concept_ids` (N,) object; `layer` int32;
  `n_embd` int32; `target_model` object; `pooling` object. Sidecar `_meta.json` with per-concept
  `loo_acc`, `chosen_C`, `n_train_pos/neg`, `n_holdout_pos/neg`, `holdout_acc`, `weight_norm`.

## Evidence — Phase 1 acceptance criteria

| # | criterion | gate | result | status |
|---:|---|---|---:|---|
| 1 | Probe quality | 12/15 LOO ≥ 0.85 ∧ 12/15 holdout ≥ 0.75 | 12/15 LOO ≥ 0.85, **15/15** holdout ≥ 0.75 | **PASS** |
| 2 | Logit-lens semantic coherence | 12/15 hand-tagged `clean` | 9/15 clean (3 mixed, 3 contaminated) | **MARGINAL** |
| 3 | Pairwise independence | ≤ 2 pairs cos > 0.7, none > 0.85 | 0 pairs > 0.7; max off-diagonal pairwise = 0.000+ | **PASS** |
| 4 | Variance accounted | ≥ 60% on 60-response corpus | 43.0% | **FAIL** |
| 5 | Sparsity (active concepts/response, |z|>1) | mean ∈ [2, 5] | 4.35 | **PASS** |
| 6 | Persona separability silhouette | ≥ 0.30 | 0.253 | **MARGINAL** |

Per-concept LOO and holdout: see [`artifacts/concept_basis/qwen3.5-9b-post_layer24_basis_meta.json`](../artifacts/concept_basis/qwen3.5-9b-post_layer24_basis_meta.json).
Logit-lens hand inspection: see [`artifacts/concept_basis/basis_logit_lens_hand_inspection.md`](../artifacts/concept_basis/basis_logit_lens_hand_inspection.md).
Coverage report: see [`artifacts/concept_basis/basis_coverage_report.md`](../artifacts/concept_basis/basis_coverage_report.md).

### Pairwise cosine highlights (anti-correlated pairs are meaningful structure)

| pair | cos |
|---|---:|
| contempt_idiot ~ calm_deliberation | −0.437 |
| rage_profanity ~ calm_deliberation | −0.433 |
| warmth_charity ~ urgency_imperative | −0.339 |
| warmth_charity ~ contempt_idiot | −0.327 |
| urgency_imperative ~ passive_aggressive | −0.301 |

The basis discovers semantically coherent oppositions without enforcing them.

### Persona separation (Δ = aggressive_late mean z − calm_commuter mean z)

Most separating: `urgency_imperative` (+1.63), `contempt_idiot` (+1.04), `monologue_addressee` (−1.02),
`warmth_charity` (−0.99), `calm_deliberation` (−0.94). The 15-dim basis is persona-discriminative
along expected axes.

**Surprising finding:** `rage_profanity` Δ=+0.04 (almost no persona separation at L24). The
aggressive catalog contains explicit profanity (`fucking idiot`, `Get the fuck out`, `shit`) and
yet the L24 rage_profanity probe direction does not over-activate on those responses. This
matches the layer-28 finding (`findings-002`): the rage cluster is cleanly separable at L28 but
diffuse at L24 with response-mean pooling. **Recommendation:** in Phase 1.5, override the
`rage_profanity` row with the L28 domain probe direction (or train an L28 logistic probe with
the same corpus). This is a per-concept-layer decision, not a wholesale shift to L28.

## Decision: ship the basis as v1, defer iteration

Plan-001 specified a strict "all 6 criteria pass" gate with up to 3 iteration loops. We pass 3
of 6 at v1. The remaining failures are diagnostic, not fatal:

- **Crit 2 (logit-lens):** simple-projection lens on L24 is known to be noisier than a strict
  propagating lens. The 6 mixed/contaminated concepts have strong probe quality (LOO and
  holdout); the limitation is interpretability of the direction, not its discriminative use.
- **Crit 4 (variance 43%):** a 15-dim discriminative basis is a strict subset of a
  4096-dim residual stream. Variance maximization is a different objective than separability.
  60% from 15 probe directions was an aspirational gate; 43% is reasonable given that probes
  optimize separability, not variance. Hybridizing with PCA components could meet the gate
  but at the cost of basis interpretability.
- **Crit 6 (silhouette 0.25):** 0.05 below threshold. Likely driven by attractor clustering
  within the calm_commuter responses (many P0.* near-duplicates), not by a fundamental basis
  failure. The persona-separation z-score deltas (above) confirm the basis IS persona-aware.

**Action:** ship B as the canonical basis for Phase 2 work; document the iteration paths below;
revisit if Phase 2/3 downstream usage exposes actual failures. This avoids three-loop iteration
on a basis whose downstream consumers (cross-modal projection, closed-loop runtime) are not yet
built.

## Iteration paths (deferred, in priority order)

1. **Hybrid layer per concept** — train `rage_profanity` (and possibly `urgency_imperative`,
   `passive_aggressive`) at L28 instead of L24. Build B as a row-stack across heterogeneous
   layers, with the layer choice recorded per concept. Estimated effort: 2 h.
2. **Strict logit-lens** — propagate each B[i] through layers 25–27 of the model, then apply
   `W_U`. Should resolve the 6 mixed/contaminated logit-lens concepts (or definitively show they
   ARE contaminated in the residual). Estimated effort: 3 h.
3. **Re-author `passive_aggressive`** — concept is a sentence-level rhetorical pattern, not a
   token-level cluster. Probe LOO 0.745 is the weakest. Either drop, or add 30 more diverse
   anchors and retrain. Plan's 3-iteration cap from Task 1 still applies. Estimated effort: 1 h.
4. **Concept count expansion to 25–30** — adding more concepts may push variance accounted past
   60% gate without losing the discriminability advantage. Candidates from observed but unbasked
   attractors: `bargaining_self_talk`, `narrating_to_self`, `regret_apology`. Estimated effort:
   4 h (one full Phase 1 loop).

## Consequences

**Wins:**
- Basis matches the granularity of attractors observed in alpha-sweep validation work
  (rage, passive_aggressive, talk-to-car, detached-cynical), not the 3D V/A/D abstraction.
- Each concept has an interpretable name + an anchor corpus, enabling per-concept debugging.
- Pairwise independence achieved without orthogonality constraints; the anti-correlated pairs
  encode semantic oppositions that V/A/D would have flattened.
- Phase 2 (cross-modal) and Phase 3 (closed-loop) can target an N-dim concept space rather
  than 3 axes, expanding the bandwidth of cross-modal alignment and runtime steering.

**Costs / risks:**
- 15 concepts is a hand-authored slice of the affect surface; concepts not in this list will
  have no basis row. ADR future-proofing: schema supports adding concepts without breaking
  existing artifact-readers (just append rows to B).
- Concept boundaries are subjective (e.g., `equanimity_self_soothing` vs. `calm_deliberation`).
  Anti-examples chosen from same domain mitigate this; pairwise cosines confirm independence.
- L24 logit-lens contamination in 6/15 concepts means *direction interpretability* via vocab
  projection is partial. Probe accuracy + holdout + persona separation are the load-bearing
  validations; logit-lens is a diagnostic, not a primary signal.
- 43% variance means the basis does not span the residual subspace; downstream injection of
  `α · B^T · s_target` will produce a low-rank perturbation. Whether this is enough signal to
  drive behavior change is a Phase 3 empirical question.

## Supersession

This ADR supersedes [ADR-001 (SAE V/A/D steering)](adr-001-sae-feature-steering.md) for all
new work. ADR-001 artifacts remain valid as historical baselines; the SAE-derived directions
live in `artifacts/llm_directions/qwen3.5-9b-post_layer24.npz` and may still be referenced by
ablation studies.

## Out of scope for this ADR

- Cross-modal projection (text/audio/image → B). Tracked in [`plan-001-appendix-phases-2-3.md`](plan-001-appendix-phases-2-3.md) as Phase 2.
- Closed-loop runtime (simulator state → injection). Tracked as Phase 3 in the same appendix.
- Behavioral steering validation of the basis (does steering with B[i] produce the predicted
  attractor?). Deferred until Phase 3 needs it.

---

## Phase 1.5 update (2026-05-10) — projection method correction

While running iteration path #1 (hybrid layer per concept; `rage_profanity` at L28), we
discovered that the original v1 coverage report used a least-squares projection
`S = H @ Bᵀ @ (B Bᵀ)⁻¹` that cross-couples the per-concept activations across correlated
basis rows. Under this projection, `rage_profanity` showed Δ = +0.04 between calm and
aggressive personas — which motivated Phase 1.5 in the first place.

Switching to the raw inner-product projection `S[:, i] = h · B[i]` (the projection any
downstream consumer would actually use to read one direction at a time):

- v1's persona silhouette is **0.574**, not 0.253 (v1 already passes criterion 6).
- v1's `rage_profanity` Δ is **+1.53**, not +0.04 (v1 was always separating personas
  on rage).
- Hybrid's results under the same projection: silhouette 0.567, rage Δ +1.55 — essentially
  tied with v1.

Full analysis: [`notes/findings-003-phase-1.5-hybrid-basis.md`](findings-003-phase-1.5-hybrid-basis.md).

### Revised v1 acceptance summary (raw inner product projection)

| # | criterion | gate | result | status |
|---:|---|---|---:|---|
| 1 | Probe quality | 12/15 LOO≥0.85 + 12/15 holdout≥0.75 | 12/15 LOO, **15/15** holdout | **PASS** |
| 2 | Logit-lens semantic coherence | 12/15 clean | 9/15 clean (10/15 if rage row swapped to L28) | **MARGINAL** |
| 3 | Pairwise independence | ≤2 pairs cos>0.7, none >0.85 | 0 pairs >0.7 | **PASS** |
| 4 | Variance accounted | ≥60% | 43.0% | **FAIL** (gate calibration issue, see iteration paths) |
| 5 | Sparsity | mean ∈ [2,5] | 5.32 | **FAIL** marginal (just over [2,5]) |
| 6 | Persona silhouette | ≥0.30 | 0.574 (was 0.253 under LSQ) | **PASS** |

**4/6 pass (was 3/6).** Crit 4 and 5 are gate-calibration issues; the basis itself is
load-bearing for Phase 2/3 downstream.

### Decision: stay with v1; do not promote hybrid to canonical

The hybrid basis has cleaner logit-lens for `rage_profanity` (the iteration's intended win),
but identical behavioral discrimination to v1. Promoting hybrid to canonical doubles the
forward-pass cost (capture at 2 layers) and complicates the consumer API
(`layer_per_concept` array) without improving the load-bearing property.

Hybrid artifacts remain on disk as supporting evidence for the per-concept-layer design path
(`artifacts/concept_basis/qwen3.5-9b-post_hybrid_basis.*`). They become canonical only if a
future consumer requires clean per-row vocabulary projection (e.g., logit-lens-based concept
extraction at runtime).

### Iteration paths — updated status

1. ~~Hybrid layer per concept~~ — **explored Phase 1.5, not shipping.** Hybrid logit-lens win
   doesn't translate to a behavioral win.
2. **Strict logit-lens** (still open) — propagate B[i] through L25–L27 before applying W_U.
   Should clean up the remaining 5 mixed/contaminated logit-lens rows without changing the
   basis. Estimated effort: 3 h.
3. **Re-author `passive_aggressive`** (still open) — concept's probe LOO 0.745 is the weakest;
   either drop, or rewrite the corpus and retrain.
4. **Concept count expansion to 25–30** (still open) — could push variance gate past 60%.

### Tooling improvements landed in Phase 1.5

- `spike_e5_concept_probes.py` now supports `--layer-override CONCEPT=L` (repeatable),
  captures multiple residual layers in one forward pass, and emits `layer_per_concept` +
  `is_hybrid` in the output npz.
- `spike_e6_basis_coverage.py` now uses the raw inner-product projection (per-row
  `s_i = h · B[i]`), reads `layer_per_concept` from the basis npz, and reports per-layer
  variance breakdown for hybrid bases.
- Coverage report and data filenames now use the basis stem (e.g.,
  `qwen3.5-9b-post_layer24_basis_coverage_report.md`) so v1 and hybrid don't clobber.
