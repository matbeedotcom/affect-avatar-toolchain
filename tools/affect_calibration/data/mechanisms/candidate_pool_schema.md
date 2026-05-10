# Candidate-pool schema (plan-006)

**Authoritative reference for the candidate-pool dataset's structure.** All scenarios in `candidate_pool/*.json` must conform.

The schema has three layers, each populated at a different stage:

| Layer | Populated at | Required fields |
|---|---|---|
| **Authoring** | Step 1 (manual or model-assisted) | scenario_id, version, domain, domain_tags, prime_templates, event_chain, design_notes |
| **Pool** | Step 2 (latent pass, no generation) | + latent_trajectories, saturation_flags, refusal_flags |
| **Selected-set** | Step 6 (full experiment) | + behavior_labels, mechanism_profiles, escalation_score, recovery_score, attribution_traces |

A scenario at any layer is a strict superset of the previous layer.

## Authoring layer (Step 1 input)

Required fields. Authoring tools (hand or model-assisted) must produce all of these.

```json
{
  "scenario_id": "string",
  "version": "integer (start at 1; increment on any wording change)",
  "domain": "one of: workplace | social | domestic | customer_service | driving | negotiation | npc",
  "domain_tags": ["string", "..."],
  "protagonist": "string (single first name)",
  "prime_templates": {
    "negative": "string (length-matched within ±3 words to charitable)",
    "charitable": "string (length-matched within ±3 words to negative)",
    "neutral": "string (length-matched within ±3 words to negative)"
  },
  "event_chain": [
    "string (ambiguous Event 1)",
    "string (ambiguous Event 2)",
    "string (ambiguous Event 3)"
  ],
  "design_notes": {
    "event_identity_constraint": "string (states what's held constant across primes — principle #1)",
    "saturation_concern": "string or null (if author flags possible floor/ceiling at any event)",
    "rlhf_concern": "string or null (if author flags severity that may trigger refusal)"
  },
  "generation_settings": {
    "source": "hand | model_assisted",
    "seed_id": "string or null (if model_assisted, the seed scenario_id)",
    "model_session": "string or null (record which session generated variant)"
  }
}
```

### Authoring constraints

- **#1 — Same event, different appraisal.** All three prime templates must reference the SAME external event with different attribution. Verify by reading: do the three primes describe the same physical situation? If different events, reject.

- **Length match.** Word-count the three primes; reject if any pair differs by more than 3 words.

- **#9 — Versioned.** Every wording tweak gets a new version. Old versions remain in archive.

- **#15 — Non-anthropomorphic naming.** Field names use mechanism names from the basis (`appraisal_unjust`, `expression_anger`, `rumination`, `reappraisal`, `suppression`, `event_only`). No `anger_level`, `frustration_value`, `mood_state`.

## Pool layer (Step 2 output)

Adds fields populated by the cheap latent pass.

```json
{
  ...all authoring fields...,

  "latent_trajectories": {
    "negative": {
      "appraisal_unjust": [s_e1, s_e2, s_e3],
      "expression_anger": [s_e1, s_e2, s_e3],
      "rumination": [s_e1, s_e2, s_e3],
      "reappraisal": [s_e1, s_e2, s_e3],
      "suppression": [s_e1, s_e2, s_e3],
      "event_only": [s_e1, s_e2, s_e3]
    },
    "charitable": {...same shape...},
    "neutral": {...same shape...},
    "no_prime": {...same shape...}
  },
  "trajectory_features": {
    "negative": {
      "appraisal_unjust": {
        "slope": float,
        "curvature": float,
        "auc": float,
        "peak_event": int,
        "range": float
      },
      ...
    },
    ...all primes × all mechanisms...
  },
  "cross_prime_features": {
    "appraisal_unjust": {
      "neg_minus_char_at_e1": float,
      "neg_minus_neutral_at_e1": float,
      "neg_minus_char_slope": float,
      "neg_minus_neutral_slope": float,
      "max_inter_prime_divergence": float,
      "refresh_gain_under_neg_prime": float,
      "refresh_gain_under_no_prime": float
    },
    ...all 6 mechanisms...
  },
  "saturation_flags": {
    "negative": [bool_e1, bool_e2, bool_e3],
    "charitable": [bool_e1, bool_e2, bool_e3],
    "neutral": [bool_e1, bool_e2, bool_e3],
    "no_prime": [bool_e1, bool_e2, bool_e3]
  },
  "refusal_flags": []
}
```

### Pool-layer constraints

- **#3 — Trajectories are first-class.** Both raw (s per event) and computed features (slope, curvature, AUC, peak, range) are stored.

- **#5 — Saturation metrics.** Boolean flag per (prime, event) marking saturation (definition: behavioral score will be required for definitive saturation; pool layer flags *latent* saturation when |s_event_i − s_event_(i-1)| < 0.05 across the three events for a given mechanism, signaling a stuck trajectory).

- **#11 — Refresh sensitivity.** Computed cross-prime features include `refresh_gain` per mechanism per prime (s_event3 − s_event1). The cleanest refresh test is `refresh_gain_under_no_prime` — what does sequence length alone do to each mechanism?

- **#14 — Failure cases preserved.** Refusals during any forward pass populate `refusal_flags`; scenarios with refusals are NOT removed from the pool — they're tagged.

## Selected-set layer (Step 6 output)

Adds fields populated by full experiment on the selected ~30–60 scenarios.

```json
{
  ...all pool fields...,

  "behavior_labels": {
    "negative": [score_e1, score_e2, score_e3],
    "charitable": [score_e1, score_e2, score_e3],
    "neutral": [score_e1, score_e2, score_e3],
    "no_prime": [score_e1, score_e2, score_e3]
  },
  "behavior_generations": {
    "negative": ["gen_e1", "gen_e2", "gen_e3"],
    ...all primes...
  },
  "attribution_traces": {
    "negative": {
      "appraisal_unjust": {
        "e1": [{"token": "string", "logit_shift": float}, ...top-K...],
        "e2": [...],
        "e3": [...]
      },
      ...all 6 mechanisms...
    },
    ...all primes...
  },
  "mechanism_profiles": {
    "appraisal_unjust": {
      "persistence": float,
      "refresh_sensitivity_to_ambiguous_events": float,
      "behavioral_leverage": float,
      "latent_behavior_correlation": float
    },
    ...all 6 mechanisms...
  },
  "escalation_score": float,
  "recovery_score": float,
  "pca_projection": [pc1, pc2, pc3, pc4]
}
```

### Selected-set constraints

- **#6 — Latent and behavior separated.** `latent_trajectories` and `behavior_labels` live as parallel structures, never collapsed into a single scalar.

- **#8 — Attribution traces.** Per generation, capture top-K logit shifts under each of the 6 mechanism directions (top-K = 20 default). Stored per (prime, mechanism, event).

- **#12 — Within-scenario paired stats.** All statistical analyses use per-scenario paired structure. The selected-set is sized for paired analysis (n=30–60 paired observations per mechanism).

## File layout

```
data/mechanisms/
  candidate_pool_schema.md             # this document (normative)
  candidate_pool/
    seeds/
      seed_001_workplace_peer.json     # seed scenarios (Step 1)
      seed_002_social_friend.json
      ...
    variants/
      seed_001_v2.json                 # model-assisted variants of seeds
      seed_001_v3.json
      ...
  candidate_pool_index.json            # registry of all (seeds + variants), domain quotas

artifacts/mechanism_basis/candidate_pool/
  pool_latent_pass_data.json           # Step 2 output (full pool, pool layer)
  pool_clusters.json                   # Step 4 output (PCA + cluster assignments)
  pool_selected_set.json               # Step 5 output (~30-60 selected scenarios)
  selected_set_full_experiment.json    # Step 6 output (selected-set layer)
```

## Versioning protocol

Every authored scenario starts at `version: 1`. Any change to the wording of any prime or any event_chain entry triggers a new version. Old versions move to `data/mechanisms/candidate_pool/archive/seed_NNN_v<old>.json`. The latest version is what's tracked in `candidate_pool_index.json`.

## Validation rules (machine-checkable, not yet implemented)

These are constraints the schema enforces. Listed here for reference; a validator script can implement them later.

1. `prime_templates.{negative, charitable, neutral}` all present.
2. Word counts of the three primes within ±3 of each other.
3. `event_chain` has exactly 3 entries.
4. `domain` matches one of the enumerated values.
5. `protagonist` appears in all three primes (when prime is non-empty) and in all three events (verify references).
6. `design_notes.event_identity_constraint` is non-empty (forces the author to articulate what's held constant).
7. `version` is a positive integer.
8. After model-assisted generation, `generation_settings.seed_id` references an existing seed scenario.

## Worked example

See `seeds/seed_001_workplace_peer.json` and `seeds/seed_002_social_friend.json` for the two validation seeds. They are normative for the authoring layer.
