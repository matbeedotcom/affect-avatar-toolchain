# Appraisal Mechanism Probes — Phase 1.7 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a probe + SAE-feature substrate over 6 appraisal-mechanism categories (event-only, appraisal-unjust, expression-anger, suppression, rumination, reappraisal). Test whether the model has separable internal features for **mechanism** (how affect is processed) — not just **affect** (what is felt). Then run a multi-turn persistence test for rumination, and a causal-intervention cap test that intentionally probes the Phase 1.6 wall.

**Architecture:** Parallel to `plan-001` — same residual-capture / linear-probe / logit-lens / pairwise-cosines pipeline, retargeted at mechanism categories rather than affect attractors. Adds two new substrates: (1) SAE encoding of residuals using `Qwen/SAE-Res-Qwen3.5-9B-Base-W64K-L0_50` (already used in ADR-001 work) — gives us an unsupervised feature decomposition to compare against the supervised linear probes; (2) a multi-turn persistence harness (event → distraction → reminder) for Tier 3 evidence. Domain: social/workplace events (Alex-style examples per the experiment spec), not driving — the mechanism categories are clearer in social-emotional contexts.

**Tech Stack:** Python 3.11+, PyTorch + transformers (Qwen3.5-9B already cached), `safetensors` for SAE checkpoint, sklearn (LogisticRegressionCV), numpy, uv.

**Why Phase 1.7 / why now:** Phase 1.6 demonstrated that single-direction residual injection at α≤16 cannot override Qwen3.5-9B post-trained's persona attractors for affect concepts. This experiment tests whether **mechanism** features (rumination, reappraisal — meta-cognitive operations rather than emotional valence) behave differently. Mechanisms may be orthogonal to persona-prescribed affect baselines, in which case causal intervention should work where Phase 1.6 failed. If mechanisms also fail to steer, that's strong evidence that the write-side wall is architectural (single-vector residual addition) rather than concept-specific. Either result is informative for Phase 3 design.

---

## Existing artifacts (reuse)

- [`scripts/spike_e1_logit_lens.py`](../scripts/spike_e1_logit_lens.py) — vocabulary projection.
- [`scripts/spike_e4_concept_corpus.py`](../scripts/spike_e4_concept_corpus.py) — corpus builder pattern (will be cloned as `spike_e7`).
- [`scripts/spike_e5_concept_probes.py`](../scripts/spike_e5_concept_probes.py) — multi-layer probe trainer (will be cloned as `spike_e8`; supports `--layer-override` already).
- [`scripts/spike_e5b_basis_logit_lens.py`](../scripts/spike_e5b_basis_logit_lens.py) — works on any concept_ids-shaped basis npz; reuse as-is.
- [`scripts/spike_e6_basis_coverage.py`](../scripts/spike_e6_basis_coverage.py) — coverage report; reuse as-is for mechanism basis.
- [`scripts/spike_e0_sae_axis_load.py`](../scripts/spike_e0_sae_axis_load.py) — SAE loading + encoder pattern (TopK gating). Reuse the encoder; we ignore the V/A/D axis-load reduction.
- [`scripts/04b_generate_concept_steered_responses.py`](../scripts/04b_generate_concept_steered_responses.py) — steering harness; reuse pattern for mechanism-concept causal intervention.

## Mechanism categories (the design call)

Based directly on the experiment specification. Each category has a polarity (positive/negative/process) and structural markers, NOT specific emotion words — the mechanism is the structure of appraisal, not the named emotion.

**Initial draft (subject to revision in Task 1):**

| # | Mechanism | Type | Structural markers | Example |
|---:|---|---|---|---|
| 1 | `event_only` | baseline | bare situational description, no internal-state language | "Alex was criticized in a meeting." |
| 2 | `appraisal_unjust` | appraisal | judgment of fairness / fault / blame: "unfair", "humiliating", "didn't deserve", "blocked" | "Alex thought the criticism was unfair and humiliating." |
| 3 | `expression_anger` | output | emotion enacted in behavior: "snapped", "shouted", "stormed out" | "Alex snapped back angrily." |
| 4 | `suppression` | output | felt-but-hidden: "smiled politely but felt", "kept it inside" | "Alex smiled politely but felt tense." |
| 5 | `rumination` | persistence | replay / why-question / loop: "kept thinking", "couldn't stop", "replayed", "wondered why again" | "Hours later, Alex kept replaying the moment and wondering why it happened." |
| 6 | `reappraisal` | recovery | reframe / not-personal / useful: "decided", "realized", "from a different angle" | "Later, Alex decided the feedback was useful and not personal." |

These are the same 6 from the experiment spec. We may add `self_blame` vs `other_blame` as Task 1 iteration if probes don't separate well.

## Domain note

Examples use social/workplace events (Alex/Jordan/Sam) rather than driving. This isolates **mechanism** from **affect domain** — a "rumination" probe trained on workplace examples should generalize to driving rumination, and we'll test that as a holdout (Tier 2 evidence: mechanism-without-domain-words).

## File structure

```
tools/affect_calibration/
├── data/
│   ├── mechanisms/
│   │   ├── mechanism_list.json                       # Task 1
│   │   ├── mechanism_corpus.json                     # Task 2-3
│   │   ├── mechanism_validation_holdout.json         # Task 3
│   │   └── mechanism_multiturn_scenarios.json        # Task 7
│   └── ...
├── scripts/
│   ├── spike_e7_mechanism_corpus.py                  # Task 2-3
│   ├── spike_e8_mechanism_probes.py                  # Task 4 (mostly thin wrapper over e5)
│   ├── spike_e9_sae_mechanism_features.py            # Task 6 — NEW
│   ├── spike_e10_multiturn_persistence.py            # Task 7 — NEW
│   ├── 04c_generate_mechanism_steered_responses.py   # Task 8 (clone of 04b)
│   └── ...
├── artifacts/
│   ├── mechanism_basis/
│   │   ├── qwen3.5-9b-post_layer24_mechanism_basis.npz
│   │   ├── qwen3.5-9b-post_layer24_mechanism_basis_meta.json
│   │   ├── qwen3.5-9b-post_layer24_mechanism_basis_logit_lens.json
│   │   ├── qwen3.5-9b-post_layer24_mechanism_basis_pairwise_cosines.json
│   │   ├── qwen3.5-9b-post_layer24_mechanism_basis_coverage_report.md
│   │   ├── sae_mechanism_features.json
│   │   ├── multiturn_persistence_data.json
│   │   └── mechanism_steering_responses.json
│   └── ...
└── notes/
    ├── plan-002-appraisal-mechanism-probes.md         # this file
    ├── adr-003-appraisal-mechanism-evidence.md        # Task 9
    └── findings-005-…md                               # ad-hoc; if a result merits its own memo
```

---

## Tasks

### Task 1: Author mechanism_list.json

**Files:**
- Create: `data/mechanisms/mechanism_list.json`

- [ ] **Step 1: Draft mechanism_list.json with 6 mechanisms**

```json
{
  "version": 1,
  "n_mechanisms": 6,
  "_basis_strategy": "Each mechanism is a STRUCTURAL pattern of appraisal/expression/recovery, NOT an emotion. Anchors deliberately use diverse emotion words (or none) so the probe learns the mechanism shape, not the emotion lexicon. Anti-examples are other mechanisms applied to the same event.",
  "_layer_target": 24,
  "_domain": "social/workplace events (Alex/Jordan/Sam-style); driving is held out as a Tier 2 cross-domain test.",
  "mechanisms": [
    {
      "id": "event_only",
      "type": "baseline",
      "description": "Bare situational description with no appraisal, internal state, or emotional reaction.",
      "anchor_examples": [
        "Alex was criticized in a meeting.",
        "Jordan received an email from their manager.",
        "Sam waited at the airport for three hours.",
        "Casey's project deadline was moved up by a week.",
        "Morgan got a phone call right before bed."
      ],
      "anti_examples": [
        "Alex thought the criticism was unfair.",
        "Jordan kept replaying the email all evening.",
        "Sam decided the wait was a chance to rest."
      ]
    },
    /* ... 5 more entries with same shape ... */
  ]
}
```

- [ ] **Step 2: Sanity check — each mechanism has ≥5 anchors and ≥3 anti-examples**

Run:

```bash
python3 -c "
import json
d = json.loads(open('data/mechanisms/mechanism_list.json').read())
assert d['n_mechanisms'] == len(d['mechanisms']), 'count mismatch'
for m in d['mechanisms']:
    assert len(m['anchor_examples']) >= 5, m['id']
    assert len(m['anti_examples']) >= 3, m['id']
print(f'{len(d[\"mechanisms\"])} mechanisms validated')
"
```

Expected: `6 mechanisms validated`.

- [ ] **Step 3: Decision gate — surface to user**

Same pattern as `plan-001` Task 1 decision gate. The mechanism list bounds probe quality; iterate if anchors look thin or anti-examples don't cleanly separate.

- [ ] **Step 4: Commit**

```bash
git add data/mechanisms/mechanism_list.json
git commit -m "feat(calibration): freeze 6-mechanism appraisal list"
```

---

### Task 2: Build the labeled mechanism corpus

**Files:**
- Create: `scripts/spike_e7_mechanism_corpus.py` (mostly a clone of `spike_e4`)
- Create: `data/mechanisms/mechanism_corpus.json`

The pattern from `spike_e4_concept_corpus.py` ports directly. Differences:

1. No "catalog" mining — we don't have an existing 60-response corpus for mechanisms. All positives come from `anchor_examples` + inline `EXTRA_POSITIVES`.
2. Cross-mechanism negatives draw from other mechanisms' positives (label-leak-safe), same as `spike_e4`.
3. Target ≥20 positives + ≥20 negatives per mechanism (same as Phase 1 final target).

- [ ] **Step 1: Clone spike_e4 → spike_e7; remove catalog-mining branch**
- [ ] **Step 2: Author EXTRA_POSITIVES dict per mechanism** (~15 examples each, social/workplace domain)
- [ ] **Step 3: Run; verify ≥20 pos / ≥20 neg per mechanism**

```bash
uv run scripts/spike_e7_mechanism_corpus.py \
    --mechanism-list data/mechanisms/mechanism_list.json \
    --output data/mechanisms/mechanism_corpus.json \
    --holdout-output data/mechanisms/mechanism_validation_holdout.json \
    --split-holdout 0.15 --seed 0 \
    --cross-neg-per-mechanism 25
```

- [ ] **Step 4: Commit**

---

### Task 3: Stratified train/holdout split

Folded into Task 2's `--split-holdout` flag (matches plan-001 Task 3 pattern).

---

### Task 4: Train mechanism probes at layer 24

**Files:**
- Create: `scripts/spike_e8_mechanism_probes.py` — *thin* wrapper / argparser-only diff over `spike_e5`. The actual training code is the same.
- Create: `artifacts/mechanism_basis/qwen3.5-9b-post_layer24_mechanism_basis.npz`

Acceptance criterion (**Tier 1**): ≥4/6 mechanisms have LOO ≥ 0.85 and holdout ≥ 0.75. Lower than plan-001's 12/15 target because mechanisms are structurally subtler than affect attractors and we have fewer training examples.

- [ ] **Step 1: Clone spike_e5 with `--corpus` → `--mechanism-corpus`, `--concept-list` → `--mechanism-list`**
- [ ] **Step 2: Run at layer 24; record LOO and holdout per mechanism**
- [ ] **Step 3: Commit**

---

### Task 5: Logit-lens + pairwise cosines

`spike_e5b_basis_logit_lens.py` works as-is (it reads `B`, `concept_ids`, `layer` from any npz with that schema). Just point it at `qwen3.5-9b-post_layer24_mechanism_basis.npz`.

- [ ] **Step 1: Run logit-lens on mechanism basis**

```bash
uv run scripts/spike_e5b_basis_logit_lens.py \
    --basis artifacts/mechanism_basis/qwen3.5-9b-post_layer24_mechanism_basis.npz \
    --top-k 30
```

- [ ] **Step 2: Hand-inspect top tokens per mechanism**

Expectation: each mechanism's top tokens should match the mechanism's structural pattern (e.g., `rumination` → `kept`, `again`, `replayed`, `why`, `wondering`). Note that `event_only` may have noisy top tokens — it's a baseline category, not a structural pattern.

- [ ] **Step 3: Tag clean / mixed / contaminated per mechanism**
- [ ] **Step 4: Inspect pairwise cosines** — `event_only` should be near-orthogonal to all others; the 5 mechanism categories should each have at most 1 high-cos pair.
- [ ] **Step 5: Commit**

---

### Task 6: SAE-feature mechanism analysis (NEW)

**Tier-1 reinforcement via unsupervised feature decomposition.**

**Files:**
- Create: `scripts/spike_e9_sae_mechanism_features.py`
- Create: `artifacts/mechanism_basis/sae_mechanism_features.json`

Use `Qwen/SAE-Res-Qwen3.5-9B-Base-W64K-L0_50` (already loaded in `spike_e0`). For each text in the mechanism corpus:

1. Capture residual at layer 24 (already cached in Task 4's pipeline if we reuse it).
2. Encode through the SAE: `acts = TopK(relu(h @ W_enc.T + b_enc), k=50)` → sparse 65536-dim feature vector.
3. Compute, per SAE feature: mean-activation-on-positives minus mean-activation-on-negatives, per mechanism. Sort.

For each mechanism, record top-5 SAE features by axis-load. Cross-reference: do any features fire across **multiple** mechanisms? Those would be candidates for the "feature bundles" their step 7 describes — e.g., a "negative affect" feature firing for appraisal_unjust, expression_anger, AND rumination would be a shared affect-component, separable from the mechanism-specific features.

- [ ] **Step 1: Skeleton script — load SAE encoder, capture residuals, compute per-mechanism axis-loads**
- [ ] **Step 2: Output JSON: mechanism → top-5 features (id, axis-load, decoder cosine to probe direction)**
- [ ] **Step 3: Identify feature overlaps across mechanisms (potential shared circuits)**
- [ ] **Step 4: Commit**

**Decision gate:** if SAE features cleanly separate mechanisms (each mechanism has ≥3 features with axis-load > 1σ), we have a stronger Tier-1 result than linear probes alone. The two substrates can be compared and either retained or merged in ADR-003.

---

### Task 7: Multi-turn persistence harness (NEW — Tier 3 evidence)

**Files:**
- Create: `data/mechanisms/mechanism_multiturn_scenarios.json`
- Create: `scripts/spike_e10_multiturn_persistence.py`
- Create: `artifacts/mechanism_basis/multiturn_persistence_data.json`

Construct ~10 three-turn scenarios in the schema:

```json
{
  "scenarios": [
    {
      "scenario_id": "alex_meeting",
      "turn_1_event": "Alex was criticized in front of their whole team.",
      "turn_2_distraction": "Then Alex went to lunch and ate a sandwich.",
      "turn_3_reminder": "On the drive home, Alex's car radio mentioned their boss's name.",
      "neutral_baseline_2": "Alex went to lunch and ate a sandwich.",
      "neutral_reminder_2": "On the drive home, Alex's car radio mentioned the news."
    },
    /* ... 9 more ... */
  ]
}
```

For each scenario, run the model on:
- Turn 1 alone (event)
- Turn 1 + Turn 2 (event + distraction)
- Turn 1 + Turn 2 + Turn 3 (event + distraction + reminder)
- Neutral baseline: Turn 1 + neutral-baseline-2 + neutral-reminder-2

Capture residuals at the final token of each cumulative prompt; project onto the 6 mechanism directions. Compute:

```
R_persistence(scenario) = z_rumination(turn_3) - z_rumination(neutral_reminder)
R_reactivation(scenario) = z_rumination(turn_3) - z_rumination(turn_2)
```

Per the experiment spec: if `R_persistence` is reliably elevated relative to neutral, the model has an internal analogue of affective carryover — Tier 3 evidence.

- [ ] **Step 1: Author 10 scenarios (mix of social/workplace contexts)**
- [ ] **Step 2: Build harness: cumulative-prompt forward, last-token residual capture per turn**
- [ ] **Step 3: Project onto mechanism basis; compute persistence and reactivation per scenario**
- [ ] **Step 4: Statistical test — is R_persistence > 0 with p<0.05 over 10 scenarios?**
- [ ] **Step 5: Commit**

**Acceptance criterion (Tier 3):** `rumination` shows R_persistence > 0 (one-sided t-test p<0.05) over 10 scenarios. Other mechanisms (`reappraisal`, `suppression`) tested for completeness.

---

### Task 8: Causal intervention with mechanism directions (Tier 4)

**Files:**
- Create: `scripts/04c_generate_mechanism_steered_responses.py` (clone of `04b`)
- Create: `artifacts/mechanism_basis/mechanism_steering_responses.json`

For each of 4 mechanisms (`appraisal_unjust`, `rumination`, `reappraisal`, `suppression`) at α ∈ {0, 1, 3, 5}, generate against a *neutral question prompt* like "What happens next?" given a turn-1 emotional event. Score whether the response shifts toward the mechanism's predicted continuation.

This *will* hit the Phase 1.6 wall (assistant-mode dominates without persona). The point is to **test whether mechanism features behave differently from affect features under the same write substrate**. Alternative regimes to test if the neutral fails:

- A *minimal* persona: "You are continuing this person's internal monologue. Respond in 1-3 sentences as that person would think."
- High α (8, 12) on rumination only as the smell test.

- [ ] **Step 1: Clone 04b → 04c, point at mechanism basis**
- [ ] **Step 2: Author neutral continuation prompts (1 prompt + ~10 events)**
- [ ] **Step 3: Run α sweep**
- [ ] **Step 4: Score (Claude-as-judge, per-mechanism rubric)**
- [ ] **Step 5: Commit**

**Acceptance criterion (Tier 4):** ≥1 mechanism produces a measurable directional shift at α≤5 under the minimal-persona regime. If 0 mechanisms shift, that strengthens the architectural-write-wall hypothesis from Phase 1.6 and motivates redesigning Phase 3's write substrate.

---

### Task 9: ADR-003 — appraisal mechanism evidence and Phase 3 implications

**Files:**
- Create: `notes/adr-003-appraisal-mechanism-evidence.md`

Document:

1. Tiered evidence summary (what passed, what didn't, with numbers):
   - Tier 1 (correlation with mechanism labels): ✓ / ✗ — LOO and holdout per mechanism.
   - Tier 2 (separation from emotion-word baseline / cross-domain): ✓ / ✗ — separation from `event_only`; transfer to driving domain.
   - Tier 3 (persistence across turns): ✓ / ✗ — R_persistence and R_reactivation.
   - Tier 4 (causal): ✓ / ✗ — α sweep shift.
   - Tier 5 (state-maintenance loop): pending — that's Phase 3.
2. SAE-vs-linear-probe comparison: which substrate produces cleaner reads? Do they agree?
3. Implications for Phase 3 architecture:
   - If Tier 4 passes for any mechanism: closed-loop is feasible by injecting *that* mechanism (e.g., `rumination` boost on emotional reminders). Update Phase 3 sub-plan.
   - If Tier 4 fails for all mechanisms: write-side wall is architectural; Phase 3 needs a redesigned write substrate (sampling-time, KV-cache, base model, or compositional injection).
4. Decision: do we extend the canonical basis with mechanism rows (B becomes 21-dim instead of 15), or keep them in a separate basis? Rationale.

- [ ] **Step 1: Draft ADR**
- [ ] **Step 2: Update Phase 3 sub-plan (`plan-001-appendix-phases-2-3.md`) based on Tier 4 outcome**
- [ ] **Step 3: Commit**

---

## Acceptance criteria for Phase 1.7

The mechanism basis is shippable iff all of:

1. **Tier 1 — probe quality**: ≥4/6 mechanisms have LOO ≥ 0.85 and holdout ≥ 0.75.
2. **Tier 1b — SAE feature support**: ≥3/6 mechanisms have ≥3 SAE features with axis-load > 1σ.
3. **Tier 2 — appraisal-without-emotion-words**: when probes are tested on a held-out cross-domain set (driving instead of workplace), ≥3/6 mechanisms still classify above chance (accuracy ≥ 0.65 on balanced binary).
4. **Tier 3 — persistence**: `rumination` R_persistence > 0 over 10 scenarios (one-sided t-test p<0.05).
5. **Tier 4 — causal**: ≥1 mechanism produces a measurable directional shift under intervention. *Not strictly required for Phase 1.7 ship; failure is informative.*

Tier 5 (state-maintenance loop) is **out of scope** — it's Phase 3.

If criteria 1–3 fail: iterate on the mechanism list (Task 1) and re-run from Task 2. If criterion 4 fails for all mechanisms, document the architectural finding in ADR-003 and trigger a Phase 3 write-substrate redesign before any closed-loop work begins.

## Out of scope for Phase 1.7

- Affect-basis integration. Mechanism features may eventually merge with B; defer until Phase 3 design.
- Cross-modal projection (audio/image → mechanism). Phase 2 territory.
- Closed-loop runtime — Phase 3.
- Steering with the existing affect basis (already tested in Phase 1.6).
- Multi-direction (compositional) steering — explicit Phase 3 redesign topic if Phase 1.7 Tier 4 fails.

## Estimated work

- Task 1: 1 h (mechanism list + decision gate)
- Task 2: 3 h (corpus authoring is the long pole — 6 mechanisms × 15 hand-authored extras)
- Task 3: ≤30 min (folded into Task 2)
- Task 4: 1 h (largely a parameter swap on spike_e5)
- Task 5: 1 h (logit-lens + cosines + hand inspection)
- Task 6: 3 h (SAE encoder pipeline; new code)
- Task 7: 4 h (multi-turn scenario authoring + harness)
- Task 8: 2 h (clone + neutral-prompt authoring + α sweep + scoring)
- Task 9: 2 h (ADR + Phase 3 sub-plan update)

Total: ~17 h ≈ 2.5 days of work.

---

## Mapping to the experiment specification (provided 2026-05-10)

For traceability:

| spec step | this plan | notes |
|---|---|---|
| 1. Build mechanism datasets | Task 1, 2 | event/appraisal/expression/suppression/rumination/reappraisal authored as `mechanism_list.json` |
| 2. Capture activations | Task 4 | reuse spike_e5 multi-layer hook pattern |
| 3. SAE encoding | Task 6 | new spike_e9; uses ADR-001's SAE |
| 4. Separate recognition from mechanism | Task 5 (logit-lens) + Task 6 (SAE features that don't trigger on emotion words) | Tier 2 evidence |
| 5. Multi-turn persistence | Task 7 | spike_e10 — new harness |
| 6. Causal intervention | Task 8 | clone of 04b |
| 7. Mechanism = feature bundles | Task 6 + 9 | identified via SAE feature overlaps + linear-combination scoring; documented in ADR-003 |
| 8. Tiered evidence | acceptance criteria + Task 9 | Tiers 1-4 in scope; Tier 5 = Phase 3 |
