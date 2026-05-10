#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "torch>=2.4",
#     "transformers>=4.46",
#     "huggingface_hub>=0.23",
#     "numpy>=1.26",
# ]
# ///
"""SAE-feature corroboration for the mechanism basis (Phase 1.8 Task C / Tier 1b).

For each mechanism, encode mechanism-positive and mechanism-negative texts through
Qwen-Scope's TopK SAE at layer 24. Compute per-feature axis-load:
    axis_load[i] = mean(act[i] | positive) − mean(act[i] | negative)

Identify SAE features with axis-load > 1σ above the mean for that mechanism. If
≥3/6 mechanisms have ≥3 such features, mechanism categories are independently
discoverable in the SAE's unsupervised feature decomposition (Tier 1b PASS).

Optionally: for each top-5 SAE feature, compute decoder-vector cosine with the
linear-probe direction. High cosine means SAE feature ↔ linear probe agreement.

Output: artifacts/mechanism_basis/sae_mechanism_features.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--basis", type=Path, required=True,
                   help="Mechanism basis npz (for decoder-cosine comparison).")
    p.add_argument("--mechanism-corpus", type=Path, required=True)
    p.add_argument("--mechanism-list", type=Path, required=True)
    p.add_argument("--sae-repo", type=str, default="Qwen/SAE-Res-Qwen3.5-9B-Base-W64K-L0_50")
    p.add_argument("--sae-layer", type=int, default=24)
    p.add_argument("--sae-k", type=int, default=50)
    p.add_argument("--target-model", type=str, default=None,
                   help="HF id; defaults to npz['target_model'].")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="bfloat16")
    p.add_argument("--max-tokens-per-text", type=int, default=128)
    p.add_argument("--top-k-features", type=int, default=5)
    p.add_argument("--output", type=Path, required=True)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    import torch
    import torch.nn.functional as F
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    DTYPE = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[args.dtype]

    print(f"[1/5] Loading basis from {args.basis}", file=sys.stderr)
    npz = np.load(args.basis, allow_pickle=True)
    B = np.asarray(npz["B"], dtype=np.float32)
    mech_ids = [str(c) for c in npz["concept_ids"]]
    target_model = args.target_model or str(npz["target_model"])
    print(f"      B={B.shape} mechanisms={mech_ids}", file=sys.stderr)

    print(f"[2/5] Loading mechanism corpus from {args.mechanism_corpus}", file=sys.stderr)
    corpus = json.loads(args.mechanism_corpus.read_text())

    # Build texts list per mechanism (positives + negatives)
    texts_per_mech: dict[str, dict[str, list[str]]] = {}
    all_texts: set[str] = set()
    for mid in mech_ids:
        pos = [ex["text"] for ex in corpus["mechanism_to_examples"][mid]]
        neg = [ex["text"] for ex in corpus["mechanism_to_anti_examples"][mid]]
        texts_per_mech[mid] = {"pos": pos, "neg": neg}
        all_texts.update(pos)
        all_texts.update(neg)
    unique_texts = sorted(all_texts)
    print(f"      {len(mech_ids)} mechanisms; {len(unique_texts)} unique texts", file=sys.stderr)

    print(f"[3/5] Loading SAE {args.sae_repo} layer {args.sae_layer}", file=sys.stderr)
    sae_path = hf_hub_download(repo_id=args.sae_repo, filename=f"layer{args.sae_layer}.sae.pt")
    sd = torch.load(sae_path, map_location="cpu", weights_only=True)
    W_enc = sd["W_enc"].to(device=args.device, dtype=DTYPE)  # (d_sae, d_model)
    b_enc = sd["b_enc"].to(device=args.device, dtype=DTYPE)  # (d_sae,)
    has_decoder = "W_dec" in sd
    if has_decoder:
        W_dec = sd["W_dec"].to(device=args.device, dtype=torch.float32)  # (d_sae, d_model) or transpose
        # Some SAE checkpoints store W_dec as (d_model, d_sae); detect
        if W_dec.shape[0] == W_enc.shape[1] and W_dec.shape[1] == W_enc.shape[0]:
            # (d_model, d_sae) → transpose to (d_sae, d_model) for row-as-feature convention
            W_dec = W_dec.T.contiguous()
        print(f"      W_enc={tuple(W_enc.shape)} W_dec={tuple(W_dec.shape)}", file=sys.stderr)
    else:
        print(f"      W_enc={tuple(W_enc.shape)} (no W_dec in checkpoint — skipping decoder-cosine)", file=sys.stderr)
    d_sae, d_model = W_enc.shape

    print(f"[4/5] Loading {target_model} ({args.dtype}) on {args.device}", file=sys.stderr)
    tokenizer = AutoTokenizer.from_pretrained(target_model)
    model = (
        AutoModelForCausalLM.from_pretrained(target_model, torch_dtype=DTYPE)
        .to(args.device)
        .eval()
    )

    # Forward each text → mean-pool L24 residual → SAE-encode (TopK)
    captured: dict = {}
    def hook(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        captured["h"] = h.detach()
    handle = model.model.layers[args.sae_layer].register_forward_hook(hook)

    # text → sparse SAE activation (d_sae,)
    text_to_acts: dict[str, np.ndarray] = {}
    t0 = time.perf_counter()
    try:
        for i, text in enumerate(unique_texts):
            inp = tokenizer(text, return_tensors="pt", truncation=True, max_length=args.max_tokens_per_text).to(args.device)
            with torch.no_grad():
                model(**inp)
            # Mean-pool over sequence
            h = captured["h"][0].mean(dim=0).to(dtype=DTYPE)  # (d_model,)
            # TopK SAE encoder
            pre = h @ W_enc.T + b_enc  # (d_sae,)
            acts = F.relu(pre)
            topk_vals, topk_idx = torch.topk(acts, k=args.sae_k)
            out_sparse = torch.zeros_like(acts)
            out_sparse.scatter_(0, topk_idx, topk_vals)
            text_to_acts[text] = out_sparse.cpu().to(torch.float32).numpy()
            if (i + 1) % 50 == 0 or i == len(unique_texts) - 1:
                print(f"      [{i+1}/{len(unique_texts)}] elapsed={time.perf_counter()-t0:.1f}s", file=sys.stderr)
    finally:
        handle.remove()

    # Free model — keep W_enc / W_dec on GPU
    del model
    import gc; gc.collect()
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()

    print(f"[5/5] Computing per-mechanism axis-loads", file=sys.stderr)
    per_mech: dict[str, dict] = {}
    n_pass_3features_1sigma = 0
    for mech_idx, mid in enumerate(mech_ids):
        pos_texts = texts_per_mech[mid]["pos"]
        neg_texts = texts_per_mech[mid]["neg"]
        # Stack acts
        acts_pos = np.stack([text_to_acts[t] for t in pos_texts], axis=0)  # (n_pos, d_sae)
        acts_neg = np.stack([text_to_acts[t] for t in neg_texts], axis=0)  # (n_neg, d_sae)
        # Axis-load per feature
        axis_load = acts_pos.mean(axis=0) - acts_neg.mean(axis=0)  # (d_sae,)

        # Distribution stats — use only features with non-zero axis-load to compute σ
        # (the vast majority are exactly 0 due to TopK sparsity; including them deflates σ)
        nonzero_mask = axis_load != 0
        if nonzero_mask.sum() > 0:
            nonzero_loads = axis_load[nonzero_mask]
            mean_load = float(nonzero_loads.mean())
            std_load = float(nonzero_loads.std())
        else:
            mean_load, std_load = 0.0, 0.0

        # Features with axis-load > mean + 1σ
        threshold = mean_load + std_load
        n_above_1sigma = int((axis_load > threshold).sum())

        # Top-K features by axis-load
        topk_idx = np.argsort(-axis_load)[: args.top_k_features]
        top_features = []
        for fid in topk_idx:
            entry = {
                "feature_id": int(fid),
                "axis_load": float(axis_load[fid]),
                "n_pos_active": int((acts_pos[:, fid] > 0).sum()),
                "n_neg_active": int((acts_neg[:, fid] > 0).sum()),
                "mean_act_pos": float(acts_pos[:, fid].mean()),
                "mean_act_neg": float(acts_neg[:, fid].mean()),
            }
            if has_decoder:
                # Decoder vector for this feature
                w_dec_i = W_dec[fid].cpu().numpy()
                w_dec_i_norm = w_dec_i / (np.linalg.norm(w_dec_i) + 1e-12)
                B_i = B[mech_idx]
                B_i_norm = B_i / (np.linalg.norm(B_i) + 1e-12)
                entry["decoder_cosine_with_probe"] = float(w_dec_i_norm @ B_i_norm)
            top_features.append(entry)

        per_mech[mid] = {
            "n_pos_examples": len(pos_texts),
            "n_neg_examples": len(neg_texts),
            "axis_load_nonzero_mean": mean_load,
            "axis_load_nonzero_std": std_load,
            "n_features_above_1sigma": n_above_1sigma,
            "top_features": top_features,
        }

        if n_above_1sigma >= 3:
            n_pass_3features_1sigma += 1

        # Console report
        feat_str = ", ".join(f"{e['feature_id']}({e['axis_load']:+.2f})" for e in top_features[:3])
        deco_str = ""
        if has_decoder and top_features:
            cos = top_features[0].get("decoder_cosine_with_probe", 0.0)
            deco_str = f"  top1_dec_cos={cos:+.3f}"
        flag = "✓" if n_above_1sigma >= 3 else " "
        print(f"  {mid:25s} n>1σ={n_above_1sigma:>4d}  σ={std_load:.3f}  top3=[{feat_str}]{deco_str}  {flag}",
              file=sys.stderr)

    # Cross-mechanism feature reuse
    feature_to_mechs: dict[int, list[str]] = {}
    for mid, info in per_mech.items():
        for f in info["top_features"]:
            feature_to_mechs.setdefault(f["feature_id"], []).append(mid)
    shared = {fid: mechs for fid, mechs in feature_to_mechs.items() if len(mechs) > 1}

    if shared:
        print(f"\nFeatures appearing in top-{args.top_k_features} for multiple mechanisms:", file=sys.stderr)
        for fid, mechs in sorted(shared.items()):
            print(f"  feature {fid}: {mechs}", file=sys.stderr)
    else:
        print(f"\nNo SAE features shared across multiple mechanisms' top-{args.top_k_features}.", file=sys.stderr)

    print(f"\nGate (Tier 1b): {n_pass_3features_1sigma}/{len(mech_ids)} mechanisms with ≥3 features axis-load > 1σ "
          f"(target: ≥3/6) → {'PASS' if n_pass_3features_1sigma >= 3 else 'FAIL'}", file=sys.stderr)

    payload = {
        "metadata": {
            "target_model": target_model,
            "sae_repo": args.sae_repo,
            "sae_layer": args.sae_layer,
            "sae_k": args.sae_k,
            "d_sae": d_sae,
            "d_model": d_model,
            "has_decoder": has_decoder,
        },
        "mechanism_ids": mech_ids,
        "per_mechanism": per_mech,
        "shared_features_across_mechanisms": {str(fid): mechs for fid, mechs in shared.items()},
        "summary": {
            "n_pass_3features_1sigma": n_pass_3features_1sigma,
            "tier1b_gate_pass": bool(n_pass_3features_1sigma >= 3),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nwrote {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
