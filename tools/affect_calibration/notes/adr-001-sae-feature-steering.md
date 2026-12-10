# ADR-001 — Adopt Qwen-Scope SAE features for V/A/D steering directions

**Date**: 2026-05-09
**Status**: Accepted
**Decision driver**: Spike `spike_e0_sae_axis_load.py` results (this date)

## Context

The calibration pipeline currently extracts V/A/D steering directions via
contrastive prompt pairs run through the target LLM at a configured residual
layer (`03_extract_llm_directions.py`, persona-vectors pipeline per Chen et al.
2025). Per-axis direction = mean(pos response activations) − mean(neg response
activations), L2-normalized.

Limitations:

- Hand-authored or auto-generated contrast pairs; quality bounds the direction.
- Single direction per axis; no compositional structure.
- Re-runs require LLM forward passes over the full pair set.
- Direction may confound multiple semantic dimensions (sparsity not enforced).

Qwen-Scope released TopK SAEs over Qwen3 / Qwen3.5 residual streams in April 2026,
including [`Qwen/SAE-Res-Qwen3.5-9B-Base-W64K-L0_50`](https://huggingface.co/Qwen/SAE-Res-Qwen3.5-9B-Base-W64K-L0_50)
(d_sae=65536, d_model=4096, 32 layers, K=50). Spike `e0` evaluated whether SAE
features can replace contrastive directions and whether the base-trained SAE
holds up on the post-trained model used for persona-card prompting.

## Decision

Adopt SAE features as the primary V/A/D direction source for Qwen3.5-9B.
Implement `03c_extract_llm_directions_sae.py` to consume spike reports and emit
the existing `.npz` schema (`D`, `n_embd`, `layer`, `axes`, `pooling`) for
compatibility with `04_validate_pipeline.py` and downstream runtime nodes.

**Canonical configuration (Qwen3.5-9B post-trained)**:

- Layer: **24** (best combined SNR: V=118, A=95, D=113)
- SAE: `Qwen/SAE-Res-Qwen3.5-9B-Base-W64K-L0_50`, layer 24 checkpoint
- Direction: weighted sum of top-K SAE decoder columns, weighted by per-feature
  axis load (`mean(act | pos) − mean(act | neg)`), L2-normalized.
- Pooling label: `sae_axis_load_topk` (distinguishes from `response_mean`).

## Evidence

Per-layer SNR (top-1 axis load / std of all loads), pairs from
`npc-steering/data/contrastive_pairs.json`:

| Layer | V base / post | A base / post | D base / post |
|---:|---:|---:|---:|
| 4 | 87.74 / 93.88 | 68.60 / 69.32 | 84.42 / 97.24 |
| 8 | 95.37 / 82.55 | 121.76 / 109.29 | 69.39 / 79.50 |
| 12 | 107.35 / 106.22 | 71.52 / 81.89 | 74.51 / 91.65 |
| 16 | 98.01 / 100.59 | 70.31 / 68.22 | 60.79 / 56.35 |
| 20 | 97.74 / 99.51 | 97.29 / 110.52 | 87.88 / 76.76 |
| **24** | 114.51 / **118.20** | 66.71 / **95.16** | 71.65 / **113.06** |
| 28 | 71.24 / 75.68 | 78.07 / 74.78 | 92.06 / 75.19 |

Stability: 18/21 axis-layer cells share the **same top-1 feature** between base
and post-trained models. Top-20 Jaccard overlap: 53–90% (mean ~67%). SAE
features are robust to post-training drift.

Layer-24 anomaly: in post-trained, feature `15547` becomes top-1 for both A and
D, replacing base's `11673` and `7663`. Post-training appears to have
concentrated arousal+dominance into a single composite feature. Worth manual
inspection on QwenScope; treat as a finding, not a bug.

## Consequences

**Wins**:

- No hand-authored contrast pairs needed for V/A/D extraction.
- Compositional structure available (top-K features per axis, not just one).
- Re-extraction is cheap once spike report exists (no LLM forward passes — only
  SAE decoder reads).
- Disentanglement enforced by SAE sparsity training.
- Cross-axis features (e.g. `8360` = pleasant+calm, `25352` = unpleasant+activated,
  `34580` = unpleasant+activated+submissive) suggest a richer steering substrate
  is available if/when we want it.

**Costs / risks**:

- Tied to specific SAE checkpoint; new model families need their own SAE
  (or fall back to contrast pairs).
- Layer-24 post-trained shifted top features for A/D — base/post-trained are
  not perfectly identical at the feature level even though they're robustly
  similar. Validation step (`04_validate_pipeline.py`) must be re-run when
  switching base ↔ post-trained.
- Adds `huggingface_hub` and an extra ~2 GB SAE checkpoint per layer to the
  artifact pipeline.

**Out of scope of this ADR**:

- Replacing contrast-pair-based extraction for non-Qwen targets (LLaMA path
  in `03b_*` retains contrastive-pair flow).
- npc-steering MLX→PyTorch port (separate task, depends on this).
- Compositional steering (writing into multiple features at once); current
  decision uses single per-axis directions for `.npz` compatibility.

## Artifacts

- Spike script: `tools/affect_calibration/scripts/spike_e0_sae_axis_load.py`
- Spike data: `tools/affect_calibration/artifacts/sae_spike/layer{N}_Qwen_Qwen3.5-9B*.{json,md}`
- Producer: `tools/affect_calibration/scripts/03c_extract_llm_directions_sae.py` (this ADR's deliverable)
- Consumer: `tools/affect_calibration/scripts/04_validate_pipeline.py` (unchanged; relies on `.npz` schema)
