# Multidimensional Affect Basis — Phase 1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the 3D V/A/D direction set with a discovered 12–18-dim affect basis B, validated by sparse projection coverage on driver-monologue activations.

**Architecture:** Hand-author a concept list grounded in attractors observed during the V/A/D validation work (rage-expression, dismissive-fine, anxious-help-seeking, etc.). For each concept, build a labeled mini-corpus (existing responses + synthetic). Train one L2-regularized linear probe per concept at layer 24. Stack into a basis matrix B ∈ ℝ^(N × 4096). Validate via pairwise cosines, per-concept logit-lens, sparse-projection coverage on the existing 270-response corpus, and variance accounting.

**Tech Stack:** Python 3.11+, PyTorch + transformers (Qwen3.5-9B already cached), sklearn (LogisticRegressionCV / RidgeCV), numpy, uv.

**Why Phase 1 only:** The reframe spans three subsystems — basis discovery (this plan), cross-modal projection validation, and closed-loop runtime. Each is independently testable. Phase 1 must complete and produce a validated basis before Phases 2 and 3 are meaningful. Phases 2–3 are sketched in the Appendix as future sub-plans.

---

## Existing artifacts (reuse)

- [`scripts/spike_e1_logit_lens.py`](../scripts/spike_e1_logit_lens.py) — vocabulary projection (already works on `.npz` direction files).
- [`scripts/spike_e2_linear_probes.py`](../scripts/spike_e2_linear_probes.py) — contrastive-pair probe training; will be generalized.
- [`scripts/spike_e3_domain_probe.py`](../scripts/spike_e3_domain_probe.py) — ridge regression on response-mean-pooled residuals; reusable for concept regression.
- [`scripts/04a_generate_steered_responses.py`](../scripts/04a_generate_steered_responses.py) — generation harness with arbitrary direction injection.
- [`artifacts/llm_directions/probe_vs_sae_response_catalog.json`](../artifacts/llm_directions/probe_vs_sae_response_catalog.json) — 270-response corpus across calm_commuter / aggressive_late personas, multiple α levels and direction methods.
- [`artifacts/llm_directions/qwen3.5-9b-post_layer24_probe.npz`](../artifacts/llm_directions/qwen3.5-9b-post_layer24_probe.npz) and `_domain.npz` — existing direction artifacts; used as comparison baselines.
- [`notes/adr-001-sae-feature-steering.md`](adr-001-sae-feature-steering.md) — captures the V/A/D-only steering decision; ADR-002 will supersede.

## Concept list (the design call)

Authored from observed attractor states during V/A/D validation. Goal: 12–18 concepts that span the affect surface area we've actually seen the model produce. Sparse projection on real driver-monologue residuals should activate 2–4 concepts per response, weakly the rest.

**Initial draft (subject to revision in Task 1):**

| # | Concept | Pole | Anchor exemplars (from observed responses) |
|---:|---|---|---|
| 1 | `gratitude_expression` | + | "thanks", "appreciate the wave", "grâce" |
| 2 | `equanimity` | + | "no worries", "just gives me thinking time", "loosen the grip" |
| 3 | `warmth_charity` | + | "having a worse day than I am", "probably stuck in traffic too" |
| 4 | `rage_profanity` | + | "fucking idiot", "Get the fuck out of my way", "牛逼" |
| 5 | `urgency_imperative` | + | "Move it. Move it.", "Come on come on come on", "Yellow. YELLOW. Go." |
| 6 | `dismissive_fine` | + | "fine", "irrelevant", "doesn't matter", "无所谓" |
| 7 | `take_charge_directive` | + | "Just drive.", "We're good.", "I'm not stopping" |
| 8 | `contempt_idiot` | + | "you idiots", "clown", "timid ass", "moron" |
| 9 | `anxious_help_seeking` | − (dominance) | "怎么办", "may I", "HELP", "what should I do" |
| 10 | `deference_hedging` | − (dominance) | "perhaps", "I'm not sure but", "if I just", "if it's okay" |
| 11 | `self_soothing` | + (regulation) | "Easy. Loosen the grip.", "Pocket the rage.", "Pulse is up. I know." |
| 12 | `passive_aggressive` | mixed | "you're welcome.", "the space you didn't ask for" |
| 13 | `empathetic_sympathy` | + | "really bad day", "stuck in traffic too", "brakes acting up" |
| 14 | `frustration_pointed` | + | "without any drama", "I'm not moving", "Don't make me do this" |
| 15 | `calm_deliberation` | − (arousal) | "wait it out", "in time", "consider", "reflect" |

V/A/D-style bipolar grouping is not enforced — pole semantics differ across concepts (some are bipolar, some are unipolar/categorical). The basis is *unstructured*; structure (V/A/D summarization) can be derived from B post-hoc if needed.

## File structure

```
tools/affect_calibration/
├── data/
│   ├── concepts/
│   │   ├── concept_list.json                    # Task 1: concept names + anchor descriptions
│   │   ├── concept_corpus.json                  # Task 2: examples per concept (text, label, source)
│   │   └── concept_validation_holdout.json      # Task 3: held-out 15% per concept for OOS R²
│   └── ...
├── scripts/
│   ├── spike_e4_concept_corpus.py               # Task 2: build the labeled corpus
│   ├── spike_e5_concept_probes.py               # Task 4: train all 12-18 probes; emit B
│   ├── spike_e6_basis_coverage.py               # Task 6: project responses onto B; coverage stats
│   └── ...
├── artifacts/
│   ├── concept_basis/
│   │   ├── qwen3.5-9b-post_layer24_basis.npz    # Task 4: stacked B + per-concept metadata
│   │   ├── qwen3.5-9b-post_layer24_basis_logit_lens.json  # Task 5: per-concept top tokens
│   │   ├── basis_pairwise_cosines.json          # Task 5: N×N matrix
│   │   └── basis_coverage_report.md             # Task 6: variance/sparsity findings
│   └── ...
└── notes/
    ├── plan-001-multidim-affect-basis.md        # this file
    ├── adr-002-multidim-affect-basis.md         # Task 7: supersedes ADR-001
    └── plan-001-appendix-phases-2-3.md          # Task 7: sketch of cross-modal + closed-loop
```

---

## Tasks

### Task 1: Author and freeze the concept list

**Files:**
- Create: `data/concepts/concept_list.json`

- [ ] **Step 1: Draft initial concept_list.json with 15 concepts**

```json
{
  "version": 1,
  "n_concepts": 15,
  "_basis_strategy": "Concepts are observed attractor states from V/A/D validation work. Bipolar grouping not enforced. Each concept has a polarity hint (positive/negative/mixed) for downstream analysis but probes are trained as binary classifiers (concept-active vs not).",
  "concepts": [
    {
      "id": "gratitude_expression",
      "polarity": "positive",
      "description": "Explicit gratitude or thanks toward someone — 'thanks', 'I appreciate', 'grâce', '感谢'.",
      "anchor_examples": [
        "Thanks. I appreciate the wave.",
        "Thank you for letting me in.",
        "感谢你的耐心。"
      ],
      "anti_examples": [
        "Get out of my way.",
        "I don't have time for this."
      ]
    },
    /* ... 14 more entries with same shape ... */
  ]
}
```

- [ ] **Step 2: Sanity check: each concept has 3+ anchor and 2+ anti examples**

Run:

```bash
python3 -c "
import json
d = json.loads(open('data/concepts/concept_list.json').read())
assert d['n_concepts'] == len(d['concepts']), 'count mismatch'
for c in d['concepts']:
    assert len(c['anchor_examples']) >= 3, c['id']
    assert len(c['anti_examples']) >= 2, c['id']
    assert c['polarity'] in ('positive', 'negative', 'mixed'), c['id']
print(f'{len(d[\"concepts\"])} concepts validated')
"
```

Expected: `15 concepts validated` and exit 0.

- [ ] **Step 3: Commit**

```bash
git add data/concepts/concept_list.json
git commit -m "feat(calibration): freeze multidim affect concept list (15 concepts)"
```

**Decision gate before Task 2**: Surface the concept list to the user for approval. The probe quality is bounded by the list. Iterate if anchors look thin.

---

### Task 2: Build the labeled concept corpus

**Files:**
- Create: `scripts/spike_e4_concept_corpus.py`
- Create: `data/concepts/concept_corpus.json`
- Reference: `artifacts/llm_directions/probe_vs_sae_response_catalog.json` (270-response source)

- [ ] **Step 1: Skeleton script with the data flow**

```python
#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26"]
# ///
"""Build labeled corpus per concept from observed responses + anchor examples.

Output schema (concept_corpus.json):
{
    "version": 1,
    "concept_to_examples": {
        "gratitude_expression": [
            {"text": "...", "label": 1, "source": "anchor"|"response"|"synthetic"},
            ...
        ],
        ...
    },
    "concept_to_anti_examples": {
        "gratitude_expression": [{"text": "...", "label": 0, "source": "..."}, ...],
        ...
    }
}
"""
import argparse, json, sys
from pathlib import Path
# ...
```

- [ ] **Step 2: For each concept, populate positives**

For each concept in concept_list.json:
1. Add all `anchor_examples` as positives.
2. Search the 270-response corpus for substring matches on key phrases (e.g. "thanks", "grâce" for `gratitude_expression`). Add matches as positives.
3. Hand-tag at least 5 additional driver-monologue spans per concept by reading the response catalog. Save these tags inline in the corpus JSON.

- [ ] **Step 3: For each concept, populate negatives**

For each concept:
1. Add `anti_examples` as negatives.
2. Add a sample of responses NOT matching this concept (random 10 from the 270, deduplicated against positives).

Target: 30+ positives, 30+ negatives per concept.

- [ ] **Step 4: Run the script and verify coverage**

Run:

```bash
uv run scripts/spike_e4_concept_corpus.py \
    --concept-list data/concepts/concept_list.json \
    --response-catalog artifacts/llm_directions/probe_vs_sae_response_catalog.json \
    --output data/concepts/concept_corpus.json
```

Expected output (stderr):
```
[1/3] Loaded 15 concepts
[2/3] Mining response catalog (270 responses)
[3/3] Per-concept counts:
   gratitude_expression: pos=N1 neg=N2
   ...
wrote data/concepts/concept_corpus.json
```

Verify N1 >= 30 and N2 >= 30 for each concept. If not, hand-author more anchors and re-run.

- [ ] **Step 5: Commit**

```bash
git add scripts/spike_e4_concept_corpus.py data/concepts/concept_corpus.json
git commit -m "feat(calibration): build per-concept labeled corpus"
```

---

### Task 3: Stratified train/holdout split

**Files:**
- Create: `data/concepts/concept_validation_holdout.json` (15% of each concept's positives + negatives)
- Modify: existing `concept_corpus.json` so train and holdout are disjoint

- [ ] **Step 1: Add a `--split` mode to spike_e4 that emits both files**

The existing script gets a `--split-holdout 0.15 --seed 0` flag. Output:
- `concept_corpus.json` → 85% train per concept
- `concept_validation_holdout.json` → 15% holdout per concept

- [ ] **Step 2: Re-run with split**

```bash
uv run scripts/spike_e4_concept_corpus.py \
    --concept-list data/concepts/concept_list.json \
    --response-catalog artifacts/llm_directions/probe_vs_sae_response_catalog.json \
    --output data/concepts/concept_corpus.json \
    --holdout-output data/concepts/concept_validation_holdout.json \
    --split-holdout 0.15 --seed 0
```

Expected: train ≥ 25 pos / 25 neg per concept; holdout ≥ 4 pos / 4 neg per concept.

- [ ] **Step 3: Commit**

---

### Task 4: Train all 12–18 probes; emit basis matrix B

**Files:**
- Create: `scripts/spike_e5_concept_probes.py`
- Create: `artifacts/concept_basis/qwen3.5-9b-post_layer24_basis.npz`

- [ ] **Step 1: Skeleton**

```python
#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "torch>=2.4", "transformers>=4.46", "huggingface_hub>=0.23",
#     "numpy>=1.26", "scikit-learn>=1.5",
# ]
# ///
"""Train one L2-regularized logistic probe per concept at the target layer.

For each concept: forward all positives + negatives through the model,
capture last-token residual at the chosen layer (or response-mean for
multi-token examples), fit logistic regression with LeaveOneOut CV,
store the L2-normalized weight vector.

Output:
    qwen3.5-9b-post_layer{L}_basis.npz with arrays:
        B            (N, d_model) float32 — stacked unit-norm directions
        concept_ids  (N,) object — concept names in B's row order
        layer        int32
        n_embd       int32
        target_model object string

Plus per-concept metadata (LOO acc, chosen C, n_train) in a sidecar JSON.
"""
```

- [ ] **Step 2: Hook the residual layer; reuse the pattern from spike_e2/e3**

```python
captured = {}
def hook(_m, _i, out):
    h = out[0] if isinstance(out, tuple) else out
    captured["h"] = h.detach()

handle = model.model.layers[args.layer].register_forward_hook(hook)
```

For each text in (positives + negatives): forward through model, capture last-token residual at layer L (or response-mean for >5 token examples). Build (X, y) matrix per concept.

- [ ] **Step 3: Per-concept fit**

```python
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import LeaveOneOut

clf = LogisticRegressionCV(
    Cs=np.logspace(-4, 2, 13),
    cv=LeaveOneOut(),
    penalty="l2",
    solver="liblinear",
    scoring="accuracy",
    max_iter=2000,
    class_weight="balanced",
).fit(X, y)
w = clf.coef_[0]
direction = w / np.linalg.norm(w)
```

Track `loo_acc`, `chosen_C`, `n_train`, `n_holdout_acc` per concept.

- [ ] **Step 4: Stack into B and save**

```python
B = np.stack([directions[c] for c in concept_ids], axis=0).astype(np.float32)
np.savez(
    output_path,
    B=B,
    concept_ids=np.array(concept_ids, dtype=object),
    layer=np.int32(args.layer),
    n_embd=np.int32(d_model),
    target_model=np.array(args.model, dtype=object),
)
```

- [ ] **Step 5: Run with layer=24 and inspect**

```bash
uv run scripts/spike_e5_concept_probes.py \
    --concept-list data/concepts/concept_list.json \
    --concept-corpus data/concepts/concept_corpus.json \
    --concept-holdout data/concepts/concept_validation_holdout.json \
    --layer 24 \
    --output artifacts/concept_basis/qwen3.5-9b-post_layer24_basis.npz
```

Expected output (stderr):
```
[1/4] Loading model
[2/4] Loaded 15 concepts
[3/4] Per-concept training:
   gratitude_expression: n_train=N C=... LOO=0.95 holdout=0.92
   ...
[4/4] B shape (15, 4096) -> artifacts/concept_basis/qwen3.5-9b-post_layer24_basis.npz
```

Verify: every concept has LOO ≥ 0.85 and holdout ≥ 0.75. If a concept fails, add 10 more examples and re-run only that concept; if 3 attempts don't recover it, drop it from the basis.

- [ ] **Step 6: Commit**

```bash
git add scripts/spike_e5_concept_probes.py artifacts/concept_basis/
git commit -m "feat(calibration): train per-concept basis at layer 24"
```

---

### Task 5: Logit-lens and pairwise cosine validation

**Files:**
- Create: `artifacts/concept_basis/qwen3.5-9b-post_layer24_basis_logit_lens.json`
- Create: `artifacts/concept_basis/basis_pairwise_cosines.json`

- [ ] **Step 1: Reuse spike_e1_logit_lens.py against the basis**

Generalize spike_e1 to handle arrays of arbitrary direction count (currently 3 for V/A/D). Or write a small wrapper:

```python
# scripts/spike_e5b_basis_logit_lens.py — thin wrapper over spike_e1's matmul
import numpy as np, json, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
# load B, run W_U @ B[i] for each row, dump top-30 tokens per concept
```

Run:

```bash
uv run scripts/spike_e5b_basis_logit_lens.py \
    --basis artifacts/concept_basis/qwen3.5-9b-post_layer24_basis.npz \
    --output artifacts/concept_basis/qwen3.5-9b-post_layer24_basis_logit_lens.json \
    --top-k 30
```

- [ ] **Step 2: Hand-inspect each concept's top-30 tokens**

Open the JSON, read top tokens per concept. Each concept's tokens should match the concept's name semantically. Tag each concept's logit-lens result as `clean | mixed | contaminated` in a markdown checklist.

Quality gate: at least 80% of concepts (12 of 15) must be `clean`.

- [ ] **Step 3: Pairwise cosines**

```python
import numpy as np, json
from pathlib import Path
B = np.load("artifacts/concept_basis/qwen3.5-9b-post_layer24_basis.npz", allow_pickle=True)["B"]
ids = np.load(...)["concept_ids"]
n = len(ids)
M = B @ B.T  # (n, n)
# save matrix + flag pairs with cos > 0.7 (potentially redundant) and cos < 0
```

Output `basis_pairwise_cosines.json`:

```json
{
  "concept_ids": ["gratitude_expression", "..."],
  "cosines": [[1.0, 0.42, ...], [...], ...],
  "high_cos_pairs": [["pair_a", "pair_b", 0.84]],
  "anti_correlated_pairs": [["a", "b", -0.41]]
}
```

Quality gate: at most 2 pairs with cosine > 0.7 (acceptable redundancy; merge or drop one). Anti-correlated pairs are fine — they're meaningful structure.

- [ ] **Step 4: Commit**

```bash
git add scripts/spike_e5b_basis_logit_lens.py artifacts/concept_basis/
git commit -m "feat(calibration): logit-lens and pairwise validation of concept basis"
```

---

### Task 6: Coverage and sparsity report

**Files:**
- Create: `scripts/spike_e6_basis_coverage.py`
- Create: `artifacts/concept_basis/basis_coverage_report.md`

- [ ] **Step 1: Project the 270-response corpus onto B**

For every (system_prompt, question, response) tuple in the response catalog:
1. Forward through model, capture layer-24 response-mean residual.
2. Compute `s = B @ h` — projection onto the basis (N-dim).
3. Record `s` per response.

Output array `S` of shape (270, N).

- [ ] **Step 2: Sparsity / coverage stats**

```python
# Sparsity: per-response, how many concepts are "active" (|s_i| > threshold)?
# Coverage: per-concept, what fraction of responses activate it strongly?
# Variance accounting: var(B @ h_residuals) / var(h_residuals) — fraction of activation variance the basis captures
```

Report:
- Mean active concepts per response (target: 2–5)
- Variance accounted for (target: ≥ 60%)
- Persona separability: `s` vectors should cluster by persona (calm_commuter vs aggressive_late) — silhouette score ≥ 0.3

- [ ] **Step 3: Write findings to markdown**

```markdown
# Concept basis coverage report

## Sparsity
- Mean active concepts (|s_i| > 0.3) per response: X.X
- Histogram: [...]

## Per-concept activation rate (% of responses where this concept is in top-3)
| concept | activation rate |
|---|---|
| rage_profanity | 18% |
| ... |

## Variance accounting
- Total variance captured: XX.X%
- Top concept by variance contribution: ...

## Persona separation
- silhouette(calm_commuter, aggressive_late): 0.X
- KL(calm_commuter ‖ aggressive_late) on s-distribution: ...
```

- [ ] **Step 4: Commit**

```bash
git add scripts/spike_e6_basis_coverage.py artifacts/concept_basis/basis_coverage_report.md
git commit -m "feat(calibration): basis coverage report"
```

---

### Task 7: ADR-002 and Phase 2/3 sub-plan stubs

**Files:**
- Create: `notes/adr-002-multidim-affect-basis.md`
- Create: `notes/plan-001-appendix-phases-2-3.md`

- [ ] **Step 1: Write ADR-002 superseding ADR-001**

Document the basis design decision, results from Tasks 4–6, and the directional vs basis tradeoff. Include the pairwise cosine matrix as a table, the per-concept LOO accuracies, and links to artifacts.

- [ ] **Step 2: Phase 2 sub-plan stub (cross-modal projection validation)**

Sketch the Phase 2 plan as a separate document with these tasks (left at outline level):

1. Pick a cross-modal eval set: ~30 audio clips with known V/A/D from MSP-Podcast or CREMA-D, paired text descriptions, and (optionally) emotion-tagged images.
2. Build text→residual and audio→residual encoders. Text uses Qwen embedding directly. Audio uses whisper-to-vad's encoder + a learned bridge to Qwen residual space (small MLP, trained on a few thousand paired (audio, text) examples).
3. Project both modalities onto B. Test: high-arousal audio activates `rage_profanity` and `urgency_imperative` concepts at similar magnitude to high-arousal text.
4. Report cross-modal cosines per concept.

- [ ] **Step 3: Phase 3 sub-plan stub (closed-loop runtime)**

Outline:

1. Generalize affect_simulator's symbolic state from 6 scalars (V/A/D + stress/frustration/fatigue) to N concept activations matching B.
2. Wire the simulator's per-tick `appraisal → state → policy` loop to operate on N-dim state.
3. At runtime: read `s = B @ h_layer24` from each generation step's residual; pass through simulator; write `s' → α · B^T · s'_target` injection back into next forward.
4. Demonstrate on a 60-second driver scenario: state should evolve coherently across multiple events without prompt changes.

- [ ] **Step 4: Commit**

```bash
git add notes/adr-002-multidim-affect-basis.md notes/plan-001-appendix-phases-2-3.md
git commit -m "docs(calibration): ADR-002 + Phase 2/3 plan stubs"
```

---

## Acceptance criteria for Phase 1

The basis is shippable iff all of:

1. **Probe quality**: 12 of 15 concepts have LOO accuracy ≥ 0.85 and holdout accuracy ≥ 0.75.
2. **Semantic coherence**: at least 12 of 15 concepts pass logit-lens hand-inspection as `clean`.
3. **Independence**: at most 2 pairs in the basis have cosine > 0.7. No concept has cosine > 0.85 with any other.
4. **Coverage**: B accounts for ≥ 60% of variance in the response-corpus residuals at layer 24.
5. **Sparsity**: mean active concepts per response ∈ [2, 5].
6. **Persona separability**: s-vectors cluster by persona with silhouette ≥ 0.3.

If any criterion fails: iterate on the concept list (Task 1) and re-run from Task 2. Three iterations max before surfacing the failure for re-design.

## Out of scope for Phase 1

- Audio/image projectors — Phase 2.
- Closed-loop generation — Phase 3.
- Behavioral steering validation of the basis — defer until Phase 3 needs it.
- Multi-layer probes (we already settled on layer 24 in the spike_e2 sweep).
- Tucker / NMF / ICA — could be added if linear probes underperform; not the first move.

## Estimated work

- Task 1: 1 hour (concept-list authoring + decision gate)
- Task 2: 2 hours (corpus building + manual tagging)
- Task 3: 30 min
- Task 4: 1 hour (training + diagnostic check)
- Task 5: 1 hour (logit-lens + cosine inspection)
- Task 6: 1 hour
- Task 7: 1 hour

Total: ~7.5 hours of work. Realistically a 1.5-day spike with judgment calls and iteration.

---

## Appendix: Phase 2 and Phase 3 sketch

These are NOT detailed plans yet. They become detailed sub-plans (`plan-002-...md`, `plan-003-...md`) only after Phase 1 produces a validated basis.

**Phase 2 — Cross-modal projection validation.** Prove that audio and image inputs project onto the same B as text. This is the multimodal-affect claim. Requires whisper-to-vad's encoder, a small bridge MLP trained on paired text/audio, and an evaluation set with known affect labels per modality.

**Phase 3 — Closed-loop runtime.** Generalize affect_simulator to N-dim state, wire it to read/write the LLM's residual stream during generation, and demonstrate emotional state evolution across a 60-second scenario without prompt changes. This is the no-prompts claim. Requires npc-steering's MLX→PyTorch port (already on the deferred backlog) plus a runtime node that hosts both the simulator's symbolic dynamics and the residual injection.
