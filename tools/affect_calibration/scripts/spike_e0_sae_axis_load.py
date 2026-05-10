#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "torch>=2.4",
#     "transformers>=4.46",
#     "huggingface_hub>=0.23",
#     "numpy>=1.26",
#     "tqdm>=4.66",
# ]
# ///
"""SAE axis-load spike — validate Qwen-Scope SAE features on V/A/D.

Replaces npc-steering's contrastive-difference probe extraction with
SAE-feature ranking. For each axis (V/A/D), accumulates post-TopK feature
activations across positive vs negative prompts and ranks features by
axis load = mean(act | pos) - mean(act | neg).

Goal: confirm that pretrained Qwen-Scope features are semantically
coherent on each axis. If yes, SAE-based steering replaces the
hand-authored contrastive-pair pipeline. If not (e.g. base/instruct
post-training drift), shelve and revisit.

Outputs:
    artifacts/sae_spike/layer{N}_{model_slug}.json
    artifacts/sae_spike/layer{N}_{model_slug}.md

Usage:
    uv run scripts/spike_e0_sae_axis_load.py --layer 16
    uv run scripts/spike_e0_sae_axis_load.py --model Qwen/Qwen3.5-9B-Instruct --layer 16
    for L in 4 8 12 16 20 24 28; do
        uv run scripts/spike_e0_sae_axis_load.py --layer $L
    done
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT = Path(__file__).resolve()
# scripts → affect_calibration → tools → affect-avatar-toolchain → steering
DEFAULT_PAIRS = SCRIPT.parents[4] / "npc-steering" / "data" / "contrastive_pairs.json"
DEFAULT_OUT_DIR = SCRIPT.parents[1] / "artifacts" / "sae_spike"

DTYPE_MAP = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def load_sae(
    repo_id: str, layer: int, device: str, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """Download SAE checkpoint for one layer and return (W_enc, b_enc).

    Decoder weights aren't needed for feature ranking; encoder alone gives
    the per-feature activations we rank by axis load.
    """
    path = hf_hub_download(repo_id=repo_id, filename=f"layer{layer}.sae.pt")
    sd = torch.load(path, map_location="cpu", weights_only=True)
    W_enc = sd["W_enc"].to(device=device, dtype=dtype)  # (d_sae, d_model)
    b_enc = sd["b_enc"].to(device=device, dtype=dtype)  # (d_sae,)
    return W_enc, b_enc


def sae_topk_acts(
    residual: torch.Tensor,
    W_enc: torch.Tensor,
    b_enc: torch.Tensor,
    k: int = 50,
) -> torch.Tensor:
    """TopK SAE encoder forward: ReLU(residual @ W_encᵀ + b_enc), keep top-k.

    Matches the training-time gating documented in the model card.

    Args:
        residual: (d_model,) — single-token residual stream activation.
        W_enc:    (d_sae, d_model) — encoder weight.
        b_enc:    (d_sae,) — encoder bias.
        k:        TopK gate (50 for L0_50 SAEs).

    Returns:
        (d_sae,) — sparse activation vector with at most k non-zero entries.
    """
    pre = residual @ W_enc.T + b_enc
    acts = F.relu(pre)
    topk_vals, topk_idx = torch.topk(acts, k=k)
    out = torch.zeros_like(acts)
    out.scatter_(0, topk_idx, topk_vals)
    return out


def last_token_residual(
    model, tokenizer, prompt: str, layer: int, device: str
) -> torch.Tensor:
    """Forward `prompt` through `model` and capture residual at `layer`'s
    output, last token position. Matches contrastive_pairs.json protocol:
    raw tokenization (no chat template), last input token readout."""
    captured: dict[str, torch.Tensor] = {}

    def hook(_module, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        captured["h"] = h.detach()

    handle = model.model.layers[layer].register_forward_hook(hook)
    try:
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            model(**inputs)
    finally:
        handle.remove()

    return captured["h"][0, -1]  # (d_model,)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", default="Qwen/Qwen3.5-9B")
    parser.add_argument(
        "--sae-repo", default="Qwen/SAE-Res-Qwen3.5-9B-Base-W64K-L0_50"
    )
    parser.add_argument(
        "--layer",
        type=int,
        default=16,
        help="Layer index 0-31; mid-stack default.",
    )
    parser.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--dtype", choices=list(DTYPE_MAP), default="bfloat16"
    )
    parser.add_argument(
        "--sae-k",
        type=int,
        default=50,
        help="TopK gating; matches L0_50 in repo name.",
    )
    args = parser.parse_args()

    if not args.pairs.exists():
        parser.error(f"--pairs file not found: {args.pairs}")

    dtype = DTYPE_MAP[args.dtype]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Loading {args.model} ({args.dtype}) on {args.device}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = (
        AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype)
        .to(args.device)
        .eval()
    )
    n_layers = len(model.model.layers)
    if not 0 <= args.layer < n_layers:
        parser.error(f"--layer must be in [0, {n_layers}); got {args.layer}")

    print(f"[2/4] Loading SAE layer {args.layer} from {args.sae_repo}")
    W_enc, b_enc = load_sae(args.sae_repo, args.layer, args.device, dtype)
    d_sae, d_model_sae = W_enc.shape
    d_model_llm = model.config.hidden_size
    if d_model_sae != d_model_llm:
        parser.error(
            f"d_model mismatch: SAE expects {d_model_sae}, "
            f"model has {d_model_llm}. Wrong SAE checkpoint?"
        )
    print(f"      d_sae={d_sae:,}  d_model={d_model_sae}  topk={args.sae_k}")

    print(f"[3/4] Loading pairs from {args.pairs}")
    pairs_data = json.loads(args.pairs.read_text())
    axes = pairs_data["axes"]
    print(f"      {len(axes)} axes: {list(axes.keys())}")

    results: dict[str, dict] = {}
    for axis_key, axis in axes.items():
        label = axis["label"]
        n = len(axis["pairs"])
        pos_acc = torch.zeros(d_sae, device=args.device, dtype=torch.float32)
        neg_acc = torch.zeros(d_sae, device=args.device, dtype=torch.float32)

        for pair in tqdm(
            axis["pairs"],
            desc=f"  {axis_key} ({label})",
            file=sys.stdout,
        ):
            for polarity, prompt in (("pos", pair["pos"]), ("neg", pair["neg"])):
                h = last_token_residual(
                    model, tokenizer, prompt, args.layer, args.device
                )
                acts = sae_topk_acts(h.to(dtype), W_enc, b_enc, k=args.sae_k)
                acts_f = acts.float()
                if polarity == "pos":
                    pos_acc += acts_f
                else:
                    neg_acc += acts_f

        pos_mean = (pos_acc / n).cpu().numpy()
        neg_mean = (neg_acc / n).cpu().numpy()
        load = pos_mean - neg_mean

        # Rank features by absolute axis load — captures both poles.
        order = np.argsort(-np.abs(load))[: args.top_k]
        top = [
            {
                "feature": int(i),
                "axis_load": float(load[i]),
                "mean_pos": float(pos_mean[i]),
                "mean_neg": float(neg_mean[i]),
                "pole": "positive" if load[i] > 0 else "negative",
            }
            for i in order
        ]

        # Separation diagnostic: top-1 axis load vs std of all loads.
        # SNR > ~5 = strong separation; < ~2 = weak/noisy axis.
        snr_top1 = float(np.abs(load[order[0]]) / (load.std() + 1e-9))
        # How many features fired at all (post-TopK union over the prompt set)?
        n_active = int(((pos_mean > 0) | (neg_mean > 0)).sum())

        results[axis_key] = {
            "label": label,
            "positive_pole": axis["positive_pole"],
            "negative_pole": axis["negative_pole"],
            "n_pairs": n,
            "snr_top1": snr_top1,
            "n_active_features": n_active,
            "top_features": top,
        }
        print(
            f"      {axis_key} ({label}): "
            f"top1_load={top[0]['axis_load']:+.3f}  "
            f"snr={snr_top1:.2f}  "
            f"active={n_active:,}/{d_sae:,}"
        )

    print("[4/4] Writing reports")
    model_slug = args.model.replace("/", "_")
    json_path = args.out_dir / f"layer{args.layer}_{model_slug}.json"
    md_path = args.out_dir / f"layer{args.layer}_{model_slug}.md"

    json_path.write_text(
        json.dumps(
            {
                "model": args.model,
                "sae_repo": args.sae_repo,
                "layer": args.layer,
                "n_layers_total": n_layers,
                "d_sae": d_sae,
                "d_model": d_model_sae,
                "sae_topk": args.sae_k,
                "dtype": args.dtype,
                "results": results,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"      {json_path}")

    md = [
        f"# SAE axis-load spike — layer {args.layer}",
        "",
        f"- **Model**: `{args.model}`",
        f"- **SAE**: `{args.sae_repo}`  (d_sae={d_sae:,}, TopK={args.sae_k})",
        f"- **Layer**: {args.layer} of {n_layers}",
        f"- **Pairs**: `{args.pairs}`",
        f"- **Dtype**: {args.dtype}",
        "",
        "## Read this file",
        "",
        "Each axis lists its top-K features ranked by absolute axis load",
        "(`mean_pos − mean_neg`). Look for **semantic coherence** when you",
        "inspect the listed feature indices on the QwenScope demo:",
        "<https://huggingface.co/spaces/Qwen/QwenScope>",
        "",
        "**SNR** = top-1 axis load / std(all axis loads). Rule of thumb:",
        "> 5 strong separation, 2–5 plausible, < 2 weak/noisy axis.",
        "",
    ]
    for axis_key, r in results.items():
        md.extend(
            [
                f"## {axis_key} — {r['label']} "
                f"({r['negative_pole']} ↔ {r['positive_pole']})",
                "",
                f"- SNR (top-1 / std): **{r['snr_top1']:.2f}**",
                f"- Active features (post-TopK union over {r['n_pairs'] * 2} prompts): "
                f"{r['n_active_features']:,} / {d_sae:,}",
                "",
                "| Rank | Feature | Pole | Axis load | Mean pos | Mean neg |",
                "|---:|---:|:---:|---:|---:|---:|",
            ]
        )
        for rank, f in enumerate(r["top_features"], 1):
            md.append(
                f"| {rank} | `{f['feature']}` | {f['pole']} | "
                f"{f['axis_load']:+.4f} | {f['mean_pos']:.4f} | "
                f"{f['mean_neg']:.4f} |"
            )
        md.append("")

    md_path.write_text("\n".join(md))
    print(f"      {md_path}")

    print("\nNext: eyeball the top features per axis. Are they coherent?")
    print("Inspect features at https://huggingface.co/spaces/Qwen/QwenScope")
    return 0


if __name__ == "__main__":
    sys.exit(main())
