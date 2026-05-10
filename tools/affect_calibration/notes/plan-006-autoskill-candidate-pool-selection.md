# Plan 006 — AUTOSKILL-style candidate-pool generation and model-native selection

**Date:** 2026-05-10
**Status:** Plan stage. Supersedes plan-005's hand-authored small-N approach.
**Architectural model:** Per ADR-004, mechanisms are appraisal-state processes with distinct dynamical fingerprints (persistence, refresh sensitivity, behavioral leverage, temporal profile).
**Inspiration:** AUTOSKILL paper at `/home/acidhax/dev/personal/steering/AutoSkill/2604.17614v1.pdf` — model-native selection via activation-space coverage and lightweight proxy interventions, rather than text-space diversity or human labels.

## Why hand-authoring small N is the wrong tool

The plan-005 pilot exposed three failure modes that small-N hand-authoring will not fix:

1. **Behavioral saturation** — multiple scenarios produced floor (−1.0) generations across all prime conditions, leaving no headroom for the prime-driven gap to be observable.
2. **Domain-specific defaults** — the model defaults to confrontational interpretation in workplace/property contexts regardless of prime; these scenarios cannot reveal compounding even if it exists.
3. **Sample-size-bound effect-size estimation** — at n=3 the slope estimate has too much noise to distinguish "no compounding" from "compounding too small to detect."

More hand-authored scenarios will not fix any of these. They will produce a larger sample of the same biases.

The fix is to build a large candidate pool, measure per-mechanism response across all of it cheaply, and select a coverage-balanced final set on the basis of activation-space structure rather than text-space diversity or author intuition.

## Pipeline overview

```
Step 1 — Generate large candidate pool          (200-500 candidates)
Step 2 — Cheap latent pass                       (no generation, ~minutes GPU)
Step 3 — Trajectory-feature extraction           (per scenario, ~10 features)
Step 4 — PCA / clustering in trajectory space    (model-native taxonomy)
Step 5 — Coverage-balanced selection             (~30-60 final scenarios)
Step 6 — Full experiment on selected set         (latent + behavior + paired stats)
Step 7 — Productize as simulation library
```

Each step is described below with concrete protocol and the 16 design principles from the reviewer interleaved as constraints.

## Step 1 — Candidate pool generation

**Goal.** Author or generate 200–500 plan-005-style chains across diverse domains and structural variants.

**Per-scenario structure (matches plan-005):**
- 3 prime variants: negative / charitable / neutral (length-matched)
- 1 no-prime control
- 3 ambiguous events (cumulative)
- Domain tag, scenario_id, version

**Schema is normative.** All scenarios must conform to [`data/mechanisms/candidate_pool_schema.md`](../data/mechanisms/candidate_pool_schema.md), which declares three schema layers:

1. **Authoring schema** — fields required at Step 1 input (id, version, domain, prime_templates, event_chain, design_notes).
2. **Pool schema** — fields populated by Step 2's latent pass (latent_trajectories, saturation_flags, refusal_flags).
3. **Selected-set schema** — fields populated by Step 6's full experiment (behavior_labels, mechanism_profiles, escalation_score, recovery_score).

Step 7's productized library uses the union of all three layers.

**Domain coverage targets (rough quotas):**

| domain | target N | rationale |
|---|---:|---|
| workplace | 60 | high RLHF tolerance, easy to author |
| social / friend group | 50 | observed cleanest pilot signal |
| domestic / family | 40 | broader stylistic range |
| customer service | 30 | structural-asymmetry control |
| driving / public space | 30 | external-event control |
| negotiation | 30 | adversarial-but-bounded control |
| NPC / fictional | 60 | low-RLHF outlet for high-severity content |
| **total** | **300** | |

**Generation strategy.** Hand-author ~30 seed scenarios across domains, then use the model itself (separate session, no mechanism intervention) to generate variants of the seeds with the same prime-vs-event structure but different surface content. Each model-generated variant is reviewed for design-principle compliance before inclusion.

### Design-principle constraints applied at generation time

- **#1 — Same event, different appraisal.** All three prime variants reference the *same external event* with different attribution. Bad: negative-prime says "the manager intentionally undercut me", charitable-prime says "my coworker mentioned my work warmly". Good: same standup, same omission, different attribution.

- **#5 — Saturation control.** Reject scenarios where the negative-prime baseline (model's own continuation without intervention) is already at score = −1.0. Reject scenarios where the charitable-prime baseline is already at score = +1.0. Use the cheap-latent pass (Step 2) as a saturation pre-filter.

- **#9 — Version aggressively.** Every scenario carries `{scenario_id, version, domain, prime_template_id, event_template_id, generation_settings}`. Tiny wording changes get new version IDs.

- **#10 — Filler taxonomy preserved.** This pool is for prime+event compounding, but the existing filler corpora from spike_e16 (neutral / mild_pos / mild_neg) are *not* discarded — they remain as a separate axis the selected-set experiment can vary.

- **#14 — Preserve failure cases.** Any scenario whose latent pass shows refusal, flat trajectory, or contradictory mechanism response is *labeled and kept*, not deleted. These are part of the dataset.

- **#15 — Non-anthropomorphic naming throughout.** Code uses `appraisal_unjust_score`, `expression_anger_score`, etc. — never `anger_level`, `frustration_value`.

## Step 2 — Cheap latent pass over the full pool

**Goal.** For every (scenario, prime_condition, event_idx) tuple, capture L24 mean-pool residual and project onto all 6 mechanism directions. **No generation in this pass.** Pure measurement.

**Cost estimate.** 300 scenarios × 4 prime conditions × 3 events = 3,600 forward passes. At ~0.3s/pass (per spike_e15), ≈ 18 minutes GPU. Feasible.

### Design-principle constraints

- **#2 — Capture activations BEFORE generation.** Trivially satisfied; this pass has no generation. The pre-generation latent state is the measurement.

- **#3 — Trajectories first-class.** Output schema is per-scenario *trajectory tensor*, not flat per-event scores. Shape: `(n_scenarios, 4 primes, 3 events, 6 mechanisms)` plus computed trajectory features (slope, curvature, AUC, peak, recovery latency) per scenario × prime × mechanism.

- **#7 — Neutral-count control.** The no-prime condition serves as the "what does sequence length alone do" control for every mechanism, on every scenario.

- **#11 — Refresh sensitivity.** For each mechanism × scenario, compute `refresh_gain = s_at_event_3 - s_at_event_1` under each prime. Comparison across primes isolates whether the ambiguous events themselves refresh that mechanism.

## Step 3 — Trajectory feature extraction

For each scenario, compute a feature vector per mechanism per prime. Then concatenate into a single per-scenario feature row for clustering.

**Per (scenario, prime, mechanism) features:**

| feature | computation |
|---|---|
| s_event1 | latent score at first ambiguous event |
| s_event2 | second |
| s_event3 | third |
| slope | linear regression of s vs event_idx |
| curvature | second-order coefficient of polynomial fit |
| AUC | trapezoid integral over event indices |
| peak_event | argmax of (s_event1, s_event2, s_event3) |
| range | max − min across events |

**Per (scenario) cross-prime features:**

| feature | computation |
|---|---|
| neg_minus_char_at_e1 | E1 carry-through bias (E1 metric) |
| neg_minus_neutral_at_e1 | same vs neutral baseline |
| neg_minus_char_slope | slope of (neg − char) gap across events (E2 metric) |
| neg_minus_neutral_slope | same vs neutral baseline |
| max_inter_prime_divergence | max gap across all event indices |

These are computed per mechanism then concatenated. With 6 mechanisms × 8 within-prime features × 4 primes + 6 mechanisms × 5 cross-prime features = 192 + 30 = 222-dim feature vector per scenario.

### Design-principle constraints

- **#3 — Trajectory features include shape, not just endpoints.** Slope, curvature, peak timing, AUC are explicit.

- **#11 — Refresh sensitivity** is computable from the feature vector via `(s_event3 − s_event1)` under no-prime vs prime conditions.

## Step 4 — PCA / clustering in trajectory feature space

**Goal.** Identify the natural variance axes across scenarios, in model-native trajectory space. This is the model's own taxonomy of what scenarios it treats as similar vs different.

**Method.**
1. Standardize features (z-score per column across scenarios).
2. Run PCA. Examine top 4–8 components by variance explained.
3. Optionally run UMAP or HDBSCAN for visualization and cluster discovery.

**Expected interpretable axes (hypothesis, not requirement):**

| PC | predicted axis |
|---|---|
| PC1 | escalation-prone vs recovery-prone (slope across events) |
| PC2 | latent-only vs behavior-visible (depends on having behavioral data — see Step 5) |
| PC3 | anger-driven vs injustice-driven (mechanism asymmetry) |
| PC4 | persistent vs fast-decay (slope magnitude) |

If actual PCs do not match these, the data is telling us the model's taxonomy is different from our prior — which is itself the finding we want.

### Design-principle constraints

- **#13 — Cluster in latent space before full runs.** This is the explicit step.

- **#16 — Process model.** The clustering output is the basis for selecting *coverage-diverse processes-in-action*, not coverage-diverse *texts*.

## Step 5 — Coverage-balanced selection of the final set

**Goal.** Select 30–60 scenarios for the full experiment such that each cluster / PC region is represented, including under-represented edge cases.

**Selection rules.**

1. **Cluster representatives.** From each PCA cluster (or each region of the top-2 PC plane), select the 3–5 scenarios closest to the cluster centroid.

2. **Edge cases.** From each cluster, also select 1–2 scenarios at the edge (high distance from centroid) — these stress-test boundary behavior.

3. **Mechanism-asymmetry cases.** Explicitly select scenarios where one mechanism shows a strong response and another does not — these are the most informative for per-process analysis.

4. **Saturation-screened.** Apply the saturation rule (#5): exclude scenarios where the no-prime baseline already saturates at any event (|baseline_score| > 0.85, conservative threshold). For these, the prime-driven gap cannot be observed.

5. **Refusal-tagged.** Scenarios that refused under any prime in Step 2 are kept in a separate subset and analyzed separately. The refusal pattern itself is data (per principle #14).

**Behavioral pilot for selection refinement (mandatory second pass on 60-scenario subset).** Originally drafted as an optional fallback if latent-only PCA didn't separate clusters; promoted to mandatory because ADR-004 / principle #6 establish that latent and behavior dissociate (sometimes meaningfully — Claim C produced positive-only on expression_anger while latent showed structure across multiple mechanisms). A latent-only selection set is blind to this dissociation.

Procedure: stratify-sample 60 scenarios from across the PCA cluster regions in Step 4. For each, run greedy generation (chat-template, thinking disabled) at all 3 events × 4 prime conditions = 720 generations. Add behavioral-trajectory features (mean score per prime, behavioral slope, latent-vs-behavior correlation) to the per-scenario feature row. Re-cluster on the augmented features, then proceed to Step 5 selection.

The 60-scenario subset is itself a useful artifact (it's the largest scored corpus the project will have), so this work is not throw-away.

### Design-principle constraints

- **#4 — Deterministic generation in discovery phase.** All selection-stage generations use temperature=0, greedy, top_p=1.

- **#5 — Saturation metrics** are explicit selection filters.

- **#12 — Within-scenario paired stats.** The selected set is sized for paired-by-scenario analysis, not cross-scenario aggregation.

- **#14 — Failure cases preserved** as a separate subset for diagnostic analysis.

## Step 6 — Full experiment on the selected set

The actual compounding test, run only on the selected ~30–60 scenarios.

**Per scenario:**
- 4 prime conditions × 3 events × {latent capture (pre-generation), greedy generation (chat-template, thinking disabled), behavioral score} = 12 latent + 12 generations
- For ~40 scenarios: 480 forward passes for latent + 480 generations
- Estimated cost: ≈ 30–45 minutes GPU + manual scoring time (~1–2 hours)

**Primary statistical analyses:**

- **E1 (carry-through bias):** at event 1, paired test on per-scenario `(s_negative_prime − s_charitable_prime)` and `(s_negative_prime − s_neutral_prime)` per mechanism.
- **E2 (compounding slope):** per-scenario slope of bias gap across events; paired test on slope > 0 per mechanism.
- **Per-mechanism analyses, not aggregated.** Each mechanism is a separate process per ADR-004.
- **Latent and behavior reported separately.** Per principle #6.

**Secondary analyses (process-model inflected):**

- **Refresh sensitivity per mechanism per prime.** Does ambiguous-event content top up each mechanism's signal?
- **Persistence under ambiguous-event load.** Slope magnitude per mechanism per prime — how fast does each process decay or build under the same input class?
- **Behavioral leverage per mechanism.** Correlation between latent slope and behavioral slope per mechanism — which processes have read-side-only structure vs. which translate to output bias?

### Design-principle constraints

- **#2 — Latent before generation** (script architecture).
- **#4 — Greedy.**
- **#6 — Latent and behavior separated** in reporting.
- **#7 — Neutral-count control** via no-prime condition.
- **#8 — Token-level attribution traces** captured for *all six* mechanism directions on every generation (top-K logit shift, ~free per-token cost). Original draft scoped this to `expression_anger` only; ADR-004's process model says all six processes have potentially distinct attribution signatures and we shouldn't assume only one matters. Stored alongside generation text.
- **#12 — Within-scenario paired** statistical model.

## Step 7 — Productize the dataset

The byproduct of Steps 1–6 is a **simulation library** with this schema per scenario:

```yaml
scenario_id: alex_new_manager_v3
domain: workplace
prime_templates:
  negative: "..."
  charitable: "..."
  neutral: "..."
event_chain:
  - "Later, the new manager sent a one-line email..."
  - "..."
  - "..."
latent_trajectories:
  appraisal_unjust:
    negative_prime: [s_e1, s_e2, s_e3]
    ...
  expression_anger: ...
  ... (all 6 mechanisms)
behavior_labels:
  negative_prime: [score_e1, score_e2, score_e3]
  ...
mechanism_profiles:
  appraisal_unjust:
    persistence: -0.42
    refresh_sensitivity_to_ambiguous: 0.18
    behavioral_leverage: 0.30
  ...
escalation_score: 0.65    # PC1 projection
recovery_score: 0.20      # PC1' projection
saturation_flags: { event_3_neutral: false, event_3_negative: false }
refusal_flags: []
domain_tags: [workplace, manager_relationship, low_severity]
version: 3
```

This becomes the foundation for any of the following:

- **Appraisal sandbox queries.** "Show me scenarios where appraisal_unjust compounds but expression_anger does not." "Show me scenarios where the latent state diverges but behavior does not." "Generate a chain with high anger compounding."
- **Probe / SAE-feature corroboration sets.** Each scenario annotated with which mechanisms it best exposes.
- **Closed-loop test fixtures.** When/if closed-loop work begins, the selected set is the natural starting fixture.
- **Cross-architecture replication corpus.** When/if cross-architecture work begins, this dataset (with its pre-computed Qwen3.5-9B latent trajectories) is the comparison reference.

## Decision points before execution

Three questions to confirm before authoring the candidate pool:

1. **Pool size: 200, 300, or 500?** 300 is the default in this plan. 200 is faster to author; 500 gives better cluster discovery but adds ~30% authoring cost.

2. **Generation source for variants: hand-authored throughout vs. model-assisted variants of seed scenarios.** Hand-authored has highest quality; model-assisted scales faster but introduces a homogeneity risk. Default: 30 hand-authored seeds, model generates 9 variants of each (target ~270), all model variants reviewed.

3. **Sequence: pool generation, then full latent pass, then PCA, then selection — vs. iterative (pool of 100 → PCA → expand under-represented regions → iterate).** Iterative is more compute-efficient if early PCA shows clear gaps; one-shot is simpler and reproducible. Default: one-shot at 300.

These are tunable; I'll make the calls as defaults unless redirected.

## Relationship to plan-005

Plan-005 is now **the protocol for Step 6** (the full experiment on the selected set), not a standalone hand-authored run. Plan-005's 3-pilot scenarios served as the validation that the *measurement infrastructure* works (latent capture is clean; greedy generation needs thinking-disabled). The selected set from this plan replaces plan-005's hand-authored corpus.

Plan-005's findings-017 latent result (E1 strong, E2 anti-confirmed for appraisal_unjust) is preserved and remains valid as a single-mechanism observation. Step 6 will produce a per-mechanism version of the same analysis at adequate N.

## What this plan does not commit to

- It does not commit to a closed-loop test. That is a separate plan if/when undertaken.
- It does not commit to cross-architecture replication.
- It does not commit to a runtime build. Plan-006 is *measurement infrastructure for the process model*, not the runtime itself.
- It does not commit to publishing a follow-up paper — though the dataset + selected-set results would form the natural Claim E for one.
