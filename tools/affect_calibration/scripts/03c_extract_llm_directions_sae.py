#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "torch>=2.4",
#     "huggingface_hub>=0.23",
#     "numpy>=1.26",
# ]
# ///
"""Extract per-axis V/A/D steering directions from SAE features.

SAE-based variant of 03_extract_llm_directions.py. Consumes a spike report
produced by spike_e0_sae_axis_load.py and the matching SAE decoder, then
emits an .npz with the same schema downstream consumers expect.

For each axis (V/A/D), the direction is a weighted sum of decoder columns
of the top-K features (ranked by absolute axis load), weighted by signed
axis load. The result is L2-normalized.

    direction_axis = normalize( Σ_i (axis_load_i * W_dec[:, feature_i]) )

Equivalent semantics to the contrastive-difference protocol but per-feature
rather than per-prompt: features that fire on positive prompts contribute
positively, features that fire on negative prompts contribute negatively,
and each feature's contribution is proportional to how strongly it
discriminates the axis.

Usage:
    # from a spike report
    uv run scripts/03c_extract_llm_directions_sae.py \\
        --spike-report artifacts/sae_spike/layer24_Qwen_Qwen3.5-9B.json \\
        --output artifacts/llm_directions/qwen3.5-9b-post_layer24.npz

    # override top-K (default 20 from spike report)
    uv run scripts/03c_extract_llm_directions_sae.py \\
        --spike-report artifacts/sae_spike/layer24_Qwen_Qwen3.5-9B.json \\
        --top-k 10 \\
        --output artifacts/llm_directions/qwen3.5-9b-post_layer24_top10.npz

The output .npz matches 03_extract_llm_directions.py's schema:
    D        — float32, shape (3, d_llm), axes ordered (V, A, D), unit-norm
    n_embd   — int32, target LLM hidden size
    layer    — int32, residual-stream layer index
    axes     — object array ['V', 'A', 'D']
    pooling  — object string 'sae_axis_load_topk' (this script's signature)

Plus SAE-specific provenance keys (read by validators that care):
    sae_repo, sae_layer, sae_top_k, sae_features_V, sae_features_A,
    sae_features_D, sae_weights_V, sae_weights_A, sae_weights_D,
    target_model
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download

AXES = ("V", "A", "D")
POOLING_TAG = "sae_axis_load_topk"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--spike-report",
        type=Path,
        required=True,
        help="JSON output from spike_e0_sae_axis_load.py.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output .npz path. Schema matches 03_extract_llm_directions.py.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Top-K features per axis (default: use all features in spike report).",
    )
    parser.add_argument(
        "--sae-repo",
        type=str,
        default=None,
        help="Override SAE repo from spike report (rarely needed).",
    )
    return parser.parse_args()


def load_decoder(repo_id: str, layer: int) -> tuple[np.ndarray, np.ndarray]:
    """Download SAE checkpoint, return (W_dec, b_dec) as float32 numpy arrays.

    W_dec shape: (d_model, d_sae) — column `i` is feature `i`'s decoder vector.
    """
    path = hf_hub_download(repo_id=repo_id, filename=f"layer{layer}.sae.pt")
    sd = torch.load(path, map_location="cpu", weights_only=True)
    W_dec = sd["W_dec"].to(dtype=torch.float32).numpy()  # (d_model, d_sae)
    b_dec = sd["b_dec"].to(dtype=torch.float32).numpy()  # (d_model,)
    return W_dec, b_dec


def axis_direction(
    features: list[dict], W_dec: np.ndarray, top_k: int | None
) -> tuple[np.ndarray, list[int], list[float]]:
    """Compute one axis's steering direction from spike-report top features.

    `features` is the spike-report's `top_features` list, already sorted by
    absolute axis load (descending). Each entry has `feature` (int) and
    `axis_load` (signed float).

    Returns (direction, used_indices, used_weights).
    """
    if top_k is not None:
        features = features[:top_k]

    indices = [int(f["feature"]) for f in features]
    weights = [float(f["axis_load"]) for f in features]

    # Weighted sum of decoder columns. W_dec[:, i] is feature i's contribution
    # to the residual stream when its activation is non-zero. Multiplying by
    # signed axis_load means features that fire on the positive pole add their
    # decoder vector positively; features that fire on the negative pole
    # subtract theirs. Result: a single direction whose addition to the
    # residual stream biases the model toward the positive pole.
    direction = np.zeros(W_dec.shape[0], dtype=np.float32)
    for idx, w in zip(indices, weights):
        direction += w * W_dec[:, idx]

    norm = np.linalg.norm(direction)
    if norm > 0:
        direction /= norm
    return direction, indices, weights


def main() -> int:
    args = parse_args()

    if not args.spike_report.exists():
        print(f"error: spike report not found at {args.spike_report}", file=sys.stderr)
        return 2

    report = json.loads(args.spike_report.read_text())
    target_model = report["model"]
    layer = int(report["layer"])
    sae_repo = args.sae_repo or report["sae_repo"]
    d_model = int(report["d_model"])
    d_sae = int(report["d_sae"])

    print(
        f"  target_model={target_model}\n"
        f"  layer={layer}  d_model={d_model}  d_sae={d_sae:,}\n"
        f"  sae_repo={sae_repo}",
        file=sys.stderr,
    )

    print(f"[1/3] Downloading SAE decoder (layer {layer})", file=sys.stderr)
    W_dec, _b_dec = load_decoder(sae_repo, layer)
    if W_dec.shape != (d_model, d_sae):
        print(
            f"error: W_dec shape {W_dec.shape} != expected ({d_model}, {d_sae})",
            file=sys.stderr,
        )
        return 2

    print("[2/3] Computing axis directions", file=sys.stderr)
    D = np.zeros((len(AXES), d_model), dtype=np.float32)
    per_axis_indices: dict[str, list[int]] = {}
    per_axis_weights: dict[str, list[float]] = {}
    for axis_idx, axis in enumerate(AXES):
        results = report["results"][axis]
        direction, indices, weights = axis_direction(
            results["top_features"], W_dec, args.top_k
        )
        D[axis_idx] = direction
        per_axis_indices[axis] = indices
        per_axis_weights[axis] = weights
        print(
            f"  {axis} ({results['label']:9s}): "
            f"{len(indices)} features  "
            f"||D||=1.000  "
            f"max|w|={max(abs(w) for w in weights):.3f}",
            file=sys.stderr,
        )

    print(f"[3/3] Writing {args.output}", file=sys.stderr)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    np.savez(
        args.output,
        D=D,
        n_embd=np.int32(d_model),
        layer=np.int32(layer),
        axes=np.array(list(AXES), dtype=object),
        pooling=np.array(POOLING_TAG, dtype=object),
        target_model=np.array(target_model, dtype=object),
        sae_repo=np.array(sae_repo, dtype=object),
        sae_layer=np.int32(layer),
        sae_top_k=np.int32(args.top_k or len(per_axis_indices["V"])),
        sae_features_V=np.array(per_axis_indices["V"], dtype=np.int32),
        sae_features_A=np.array(per_axis_indices["A"], dtype=np.int32),
        sae_features_D=np.array(per_axis_indices["D"], dtype=np.int32),
        sae_weights_V=np.array(per_axis_weights["V"], dtype=np.float32),
        sae_weights_A=np.array(per_axis_weights["A"], dtype=np.float32),
        sae_weights_D=np.array(per_axis_weights["D"], dtype=np.float32),
    )
    print(
        f"wrote D shape={D.shape} layer={layer} pooling={POOLING_TAG} -> {args.output}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
