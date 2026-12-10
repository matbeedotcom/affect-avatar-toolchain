#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "torch>=2.4",
#     "transformers>=4.46",
#     "huggingface_hub>=0.23",
#     "numpy>=1.26",
#     "scikit-learn>=1.5",
# ]
# ///
"""Linear-probe directions for V/A/D, compared head-to-head with SAE directions.

For each axis, trains an L2-regularized logistic regression (sklearn
LogisticRegressionCV with leave-one-out CV) on the residual stream at a
chosen layer. Inputs are last-token activations; labels are pos=+1 / neg=-1
from the contrastive pairs JSON. The probe's normalized weight vector is
the "learned direction" for that axis.

Outputs are compared to the SAE-derived directions via:
    - cosine similarity (per axis)
    - logit-lens top-K vocabulary tokens (per axis)
    - LOO CV accuracy of the probe

Hypothesis check: if the probe direction has better logit-lens coherence
than the SAE direction, SAE feature aggregation is suboptimal. If they
agree (cos > 0.7) and the SAE is cleaner-looking, the SAE is at-or-better.
If both are messy, the layer doesn't have a clean linear V/A/D
representation and we need a different layer or method.

Usage:
    uv run scripts/spike_e2_linear_probes.py \\
        --pairs ../../npc-steering/data/contrastive_pairs.json \\
        --layer 24 \\
        --sae-directions artifacts/llm_directions/qwen3.5-9b-post_layer24.npz \\
        --output-prefix artifacts/llm_directions/qwen3.5-9b-post_layer24_probe
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler


SCRIPT = Path(__file__).resolve()
DEFAULT_PAIRS = SCRIPT.parents[4] / "npc-steering" / "data" / "contrastive_pairs.json"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS)
    p.add_argument("--model", default="Qwen/Qwen3.5-9B")
    p.add_argument("--layer", type=int, default=24)
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--dtype", choices=["float32", "float16", "bfloat16"], default="bfloat16"
    )
    p.add_argument(
        "--sae-directions",
        type=Path,
        default=None,
        help="Optional .npz to compare against (cosine sim per axis).",
    )
    p.add_argument(
        "--output-prefix",
        type=Path,
        required=True,
        help="Outputs: <prefix>.npz, <prefix>_logit_lens.json, <prefix>_compare.md",
    )
    p.add_argument("--top-k-tokens", type=int, default=30)
    p.add_argument(
        "--standardize",
        action="store_true",
        help="StandardScale features before fitting (robust to scale variance).",
    )
    return p.parse_args()


def last_token_residuals(model, tokenizer, prompts: list[str], layer: int, device: str):
    """Return (n, d_model) numpy float32 of last-token residuals at `layer`."""
    captured: dict = {}

    def hook(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        captured["h"] = h.detach()

    handle = model.model.layers[layer].register_forward_hook(hook)
    H = []
    try:
        for p in prompts:
            inp = tokenizer(p, return_tensors="pt").to(device)
            with torch.no_grad():
                model(**inp)
            H.append(captured["h"][0, -1].float().cpu().numpy())
    finally:
        handle.remove()
    return np.stack(H, axis=0)  # (n, d_model)


def main() -> int:
    args = parse_args()

    DTYPE = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[args.dtype]

    print(f"[1/5] Loading {args.model} ({args.dtype}) on {args.device}", file=sys.stderr)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = (
        AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=DTYPE)
        .to(args.device)
        .eval()
    )
    n_layers = int(model.config.num_hidden_layers)
    d_model = int(model.config.hidden_size)
    if not (0 <= args.layer < n_layers):
        print(f"error: layer {args.layer} out of range [0, {n_layers})", file=sys.stderr)
        return 2

    print(f"[2/5] Loading pairs from {args.pairs}", file=sys.stderr)
    pairs_data = json.loads(args.pairs.read_text())
    axes = pairs_data["axes"]

    print(f"[3/5] Capturing last-token residuals at layer {args.layer}", file=sys.stderr)
    # We extract every prompt across all axes once (cheaper than per-axis re-runs).
    all_prompts: list[str] = []
    prompt_meta: list[tuple[str, int, int]] = []  # (axis, pair_idx, polarity 0=neg/1=pos)
    for axis_key, axis in axes.items():
        for i, pair in enumerate(axis["pairs"]):
            all_prompts.append(pair["pos"])
            prompt_meta.append((axis_key, i, 1))
            all_prompts.append(pair["neg"])
            prompt_meta.append((axis_key, i, 0))

    print(f"      {len(all_prompts)} prompts × forward pass", file=sys.stderr)
    H = last_token_residuals(model, tokenizer, all_prompts, args.layer, args.device)
    print(f"      H={H.shape}", file=sys.stderr)

    print(f"[4/5] Fitting per-axis L2 logistic probes (LOO CV)", file=sys.stderr)
    probe_directions: dict[str, np.ndarray] = {}
    probe_meta: dict[str, dict] = {}
    for axis_key in axes:
        # Slice X, y for this axis
        idxs = [i for i, m in enumerate(prompt_meta) if m[0] == axis_key]
        X = H[idxs]                                          # (n, d_model)
        y = np.array([prompt_meta[i][2] for i in idxs])      # (n,)  0/1
        n_pos = int(y.sum())
        n_neg = int((1 - y).sum())

        # Optionally standardize (per-feature centered, scaled to unit var).
        # Useful when the residual stream has uneven feature scales; can hurt
        # if the unscaled direction is meant to live in raw activation space.
        scaler = StandardScaler() if args.standardize else None
        Xf = scaler.fit_transform(X) if scaler is not None else X

        # LOO CV with L2-regularized logistic regression. CV picks C.
        Cs = np.logspace(-4, 2, 13)  # 1e-4 .. 1e2
        clf = LogisticRegressionCV(
            Cs=Cs,
            cv=LeaveOneOut(),           # explicit LOO; sklearn default StratifiedKFold breaks here
            penalty="l2",
            solver="liblinear",
            scoring="accuracy",
            max_iter=2000,
            class_weight="balanced",
            n_jobs=-1,
        ).fit(Xf, y)

        # CV accuracy at the chosen C
        chosen_C = float(clf.C_[0])
        # scores_[1] is shape (n_folds, len(Cs)) for class 1; pick the C column
        scores = clf.scores_[1]  # (n, len(Cs)) under LOO each "fold" is one held-out sample
        c_idx = int(np.where(np.isclose(Cs, chosen_C))[0][0]) if np.any(np.isclose(Cs, chosen_C)) else int(np.argmax(scores.mean(0)))
        loo_acc = float(scores[:, c_idx].mean())

        # The probe's weight vector. If we standardized, undo the scaling so
        # the direction lives in raw residual space.
        w_scaled = clf.coef_[0]  # (d_model,)
        if scaler is not None:
            w = w_scaled / scaler.scale_
        else:
            w = w_scaled.copy()
        # L2-normalize to unit length for direct comparison with SAE direction.
        norm = float(np.linalg.norm(w))
        direction = (w / norm) if norm > 0 else w

        probe_directions[axis_key] = direction.astype(np.float32)
        probe_meta[axis_key] = {
            "n_pos": n_pos,
            "n_neg": n_neg,
            "chosen_C": chosen_C,
            "loo_acc": loo_acc,
            "weight_norm": norm,
            "standardized": bool(args.standardize),
        }
        print(
            f"      {axis_key}: LOO acc={loo_acc:.3f}  "
            f"C={chosen_C:.3g}  ||w||={norm:.3g}  "
            f"n_pos={n_pos} n_neg={n_neg}",
            file=sys.stderr,
        )

    # Save direction npz matching schema
    print(f"[5/5] Writing artifacts (prefix: {args.output_prefix})", file=sys.stderr)
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    AXES_ORDER = ("V", "A", "D")
    D_probe = np.stack([probe_directions[a] for a in AXES_ORDER], axis=0)  # (3, d_model)

    # Use with_name to append ".npz", not with_suffix — version dots in the
    # prefix (qwen3.5-...) confuse pathlib's notion of "suffix".
    npz_path = args.output_prefix.with_name(args.output_prefix.name + ".npz")
    np.savez(
        npz_path,
        D=D_probe,
        n_embd=np.int32(d_model),
        layer=np.int32(args.layer),
        axes=np.array(list(AXES_ORDER), dtype=object),
        pooling=np.array("linear_probe_l2_loo", dtype=object),
        target_model=np.array(args.model, dtype=object),
    )
    print(f"      wrote {npz_path}  D={D_probe.shape}", file=sys.stderr)

    # Cosine sim with SAE direction (if provided)
    cos_sims: dict[str, float] = {}
    if args.sae_directions and args.sae_directions.exists():
        sae = np.load(args.sae_directions, allow_pickle=True)
        D_sae = np.asarray(sae["D"])
        if D_sae.shape == D_probe.shape:
            for i, axis in enumerate(AXES_ORDER):
                a = D_probe[i] / (np.linalg.norm(D_probe[i]) + 1e-12)
                b = D_sae[i] / (np.linalg.norm(D_sae[i]) + 1e-12)
                cos_sims[axis] = float(a @ b)
        else:
            print(
                f"warn: SAE D shape {D_sae.shape} != probe D shape {D_probe.shape}; skipping cosine",
                file=sys.stderr,
            )

    # Logit-lens vocabulary projection for probe directions
    W_U = model.lm_head.weight.detach().to(dtype=torch.float32, device="cpu").numpy()
    del model

    logit_lens: dict[str, dict] = {}
    for i, axis in enumerate(AXES_ORDER):
        direction = D_probe[i]
        logits = W_U @ direction  # (vocab,)
        order_pos = np.argsort(-logits)[: args.top_k_tokens]
        order_neg = np.argsort(logits)[: args.top_k_tokens]
        logit_lens[axis] = {
            "logit_mean": float(logits.mean()),
            "logit_std": float(logits.std()),
            "top_positive": [
                {"id": int(t), "token": tokenizer.decode([int(t)]), "logit": float(logits[t])}
                for t in order_pos
            ],
            "top_negative": [
                {"id": int(t), "token": tokenizer.decode([int(t)]), "logit": float(logits[t])}
                for t in order_neg
            ],
        }

    # Aggregate JSON
    summary = {
        "target_model": args.model,
        "layer": args.layer,
        "d_model": d_model,
        "pairs_source": str(args.pairs),
        "probe_meta": probe_meta,
        "cos_sims_vs_sae": cos_sims,
        "logit_lens": logit_lens,
    }
    summary_path = args.output_prefix.with_name(args.output_prefix.name + "_logit_lens.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"      wrote {summary_path}", file=sys.stderr)

    # Markdown report — side-by-side
    md = ["# Linear-probe vs SAE direction comparison", ""]
    md.append(f"- **Model**: `{args.model}`  **layer**: {args.layer}  d_model={d_model}")
    md.append(f"- **Pairs**: `{args.pairs}`")
    md.append(f"- **Probe**: L2-regularized logistic regression, LOO CV")
    if cos_sims:
        md.append(f"- **SAE directions**: `{args.sae_directions}`")
    md.append("")
    md.append("## Probe quality")
    md.append("")
    md.append("| Axis | n_pos | n_neg | LOO acc | chosen C | ||w|| | cos vs SAE |")
    md.append("|---|---:|---:|---:|---:|---:|---:|")
    for axis in AXES_ORDER:
        m = probe_meta[axis]
        cos = cos_sims.get(axis)
        cos_s = f"{cos:+.3f}" if cos is not None else "n/a"
        md.append(
            f"| {axis} | {m['n_pos']} | {m['n_neg']} | "
            f"{m['loo_acc']:.3f} | {m['chosen_C']:.3g} | {m['weight_norm']:.3g} | {cos_s} |"
        )
    md.append("")
    md.append("**Interpretation**:")
    md.append("- LOO acc ~0.5 → probe didn't learn anything → linear V/A/D doesn't live cleanly at this layer.")
    md.append("- LOO acc > 0.85 → probe is real; meaningful comparison possible.")
    md.append("- cos vs SAE > 0.7 → directions agree (different methods, same answer).")
    md.append("- cos vs SAE < 0.3 → methods disagree; logit-lens of each tells which is right.")
    md.append("")
    md.append("## Logit-lens of probe directions (top-K tokens)")
    md.append("")
    for axis in AXES_ORDER:
        ll = logit_lens[axis]
        md.append(f"### {axis} probe direction")
        md.append("")
        md.append(f"- logit μ={ll['logit_mean']:+.3f}  σ={ll['logit_std']:.3f}")
        md.append("")
        md.append(f"**Top {args.top_k_tokens} positive (what +α promotes):**")
        md.append("")
        for t in ll["top_positive"]:
            md.append(f"- `{t['token']}`  ({t['logit']:+.3f})")
        md.append("")
        md.append(f"**Top {args.top_k_tokens} negative (what -α promotes):**")
        md.append("")
        for t in ll["top_negative"]:
            md.append(f"- `{t['token']}`  ({t['logit']:+.3f})")
        md.append("")

    md_path = args.output_prefix.with_name(args.output_prefix.name + "_compare.md")
    md_path.write_text("\n".join(md))
    print(f"      wrote {md_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
