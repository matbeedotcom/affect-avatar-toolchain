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
"""Train one L2 logistic probe per concept and stack into the basis matrix B.

For every concept in concept_list.json:
  1. Gather positives (concept_corpus.concept_to_examples) and negatives
     (concept_corpus.concept_to_anti_examples).
  2. Forward each unique text once through the model; mean-pool the residual
     stream at the target layer to get a (d_model,) vector per text.
  3. Fit LogisticRegressionCV (LeaveOneOut, L2, liblinear) to (X, y).
  4. L2-normalize the weight vector → unit-norm direction for this concept.
  5. Score on the holdout (concept_validation_holdout) for OOS accuracy.

Output:
    artifacts/concept_basis/qwen3.5-9b-post_layer{L}_basis.npz with:
        B            (N, d_model) float32 — stacked unit-norm directions
        concept_ids  (N,) object — concept names in B's row order
        layer        int32
        n_embd       int32
        target_model object string
        pooling      object string ("response_mean")

    artifacts/concept_basis/qwen3.5-9b-post_layer{L}_basis_meta.json:
        per-concept metadata (loo_acc, chosen_C, n_train_pos, n_train_neg,
        n_holdout_pos, n_holdout_neg, holdout_acc, weight_norm).

Run:
    uv run scripts/spike_e5_concept_probes.py \\
        --concept-list data/concepts/concept_list.json \\
        --concept-corpus data/concepts/concept_corpus.json \\
        --concept-holdout data/concepts/concept_validation_holdout.json \\
        --layer 24 \\
        --output artifacts/concept_basis/qwen3.5-9b-post_layer24_basis.npz
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--concept-list", type=Path, required=True)
    p.add_argument("--concept-corpus", type=Path, required=True)
    p.add_argument("--concept-holdout", type=Path, default=None)
    p.add_argument("--model", default="Qwen/Qwen3.5-9B")
    p.add_argument("--layer", type=int, default=24)
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--dtype", choices=["float32", "float16", "bfloat16"], default="bfloat16"
    )
    p.add_argument("--max-new-tokens", type=int, default=0,
                   help="Unused; retained for symmetry with other scripts.")
    p.add_argument("--max-tokens-per-text", type=int, default=128,
                   help="Truncate each text to this many tokens before forward.")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--meta-output", type=Path, default=None,
                   help="Sidecar JSON with per-concept metadata. Defaults alongside .npz.")
    p.add_argument("--layer-override", action="append", default=[],
                   metavar="CONCEPT=L",
                   help="Override the residual layer for a specific concept (repeatable). "
                        "Example: --layer-override rage_profanity=28")
    return p.parse_args()


def parse_layer_overrides(items: list[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"--layer-override expects CONCEPT=L, got {item!r}")
        cid, lit = item.split("=", 1)
        out[cid.strip()] = int(lit.strip())
    return out


def collect_unique_texts(corpus: dict[str, Any], holdout: dict[str, Any] | None) -> list[str]:
    texts: set[str] = set()
    for src in (corpus, holdout):
        if src is None:
            continue
        for ex in (
            *(e for items in src["concept_to_examples"].values() for e in items),
            *(e for items in src["concept_to_anti_examples"].values() for e in items),
        ):
            texts.add(ex["text"])
    return sorted(texts)


def main() -> int:
    args = parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    DTYPE = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[args.dtype]

    print(f"[1/5] Loading concept inputs", file=sys.stderr)
    concept_list = json.loads(args.concept_list.read_text())
    corpus = json.loads(args.concept_corpus.read_text())
    holdout = json.loads(args.concept_holdout.read_text()) if args.concept_holdout and args.concept_holdout.exists() else None
    concept_ids = [c["id"] for c in concept_list["concepts"]]

    overrides = parse_layer_overrides(args.layer_override)
    layer_for_concept: dict[str, int] = {cid: overrides.get(cid, args.layer) for cid in concept_ids}
    layers_used = sorted(set(layer_for_concept.values()))
    print(f"      {len(concept_ids)} concepts; holdout={'yes' if holdout else 'no'}", file=sys.stderr)
    if overrides:
        print(f"      layer overrides: {overrides}", file=sys.stderr)
    print(f"      layers to capture: {layers_used}", file=sys.stderr)

    unique_texts = collect_unique_texts(corpus, holdout)
    print(f"      {len(unique_texts)} unique texts to forward", file=sys.stderr)

    print(f"[2/5] Loading {args.model} ({args.dtype}) on {args.device}", file=sys.stderr)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = (
        AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=DTYPE)
        .to(args.device)
        .eval()
    )
    n_layers = int(model.config.num_hidden_layers)
    d_model = int(model.config.hidden_size)
    for L in layers_used:
        if not (0 <= L < n_layers):
            print(f"error: layer {L} out of range [0, {n_layers})", file=sys.stderr)
            return 2

    print(f"[3/5] Capturing response-mean residuals at layers {layers_used}", file=sys.stderr)
    captured: dict[int, "torch.Tensor"] = {}

    def make_hook(layer_idx: int):
        def hook(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            captured[layer_idx] = h.detach()
        return hook

    handles = [model.model.layers[L].register_forward_hook(make_hook(L)) for L in layers_used]

    # Nested cache: text -> layer -> residual mean-pool (d_model,)
    text_to_h: dict[str, dict[int, np.ndarray]] = {}
    t0 = time.perf_counter()
    try:
        for i, text in enumerate(unique_texts):
            inp = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=args.max_tokens_per_text,
            ).to(args.device)
            with torch.no_grad():
                model(**inp)
            text_to_h[text] = {
                L: captured[L][0].float().mean(dim=0).cpu().numpy()
                for L in layers_used
            }
            if (i + 1) % 50 == 0 or i == len(unique_texts) - 1:
                elapsed = time.perf_counter() - t0
                print(f"      [{i+1}/{len(unique_texts)}] elapsed={elapsed:.1f}s", file=sys.stderr)
    finally:
        for h in handles:
            h.remove()

    # Free GPU memory before sklearn — we don't need the model anymore for fitting,
    # but we DO need lm_head later for the optional logit-lens.
    W_U = model.lm_head.weight.detach().to(dtype=torch.float32, device="cpu").numpy()
    del model
    import gc; gc.collect()
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()

    print(f"[4/5] Fitting per-concept L2 logistic probes (LOO CV)", file=sys.stderr)
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.model_selection import LeaveOneOut

    Cs = np.logspace(-4, 2, 13)
    directions: dict[str, np.ndarray] = {}
    meta: dict[str, dict] = {}

    for cid in concept_ids:
        L = layer_for_concept[cid]
        pos_train = corpus["concept_to_examples"][cid]
        neg_train = corpus["concept_to_anti_examples"][cid]
        X_train = np.stack([text_to_h[ex["text"]][L] for ex in pos_train + neg_train], axis=0)
        y_train = np.array([1] * len(pos_train) + [0] * len(neg_train), dtype=np.int32)

        clf = LogisticRegressionCV(
            Cs=Cs,
            cv=LeaveOneOut(),
            penalty="l2",
            solver="liblinear",
            scoring="accuracy",
            max_iter=2000,
            class_weight="balanced",
            n_jobs=-1,
        ).fit(X_train, y_train)

        chosen_C = float(clf.C_[0])
        scores = clf.scores_[1]  # (n_folds, len(Cs))
        c_idx = int(np.where(np.isclose(Cs, chosen_C))[0][0]) if np.any(np.isclose(Cs, chosen_C)) else int(np.argmax(scores.mean(0)))
        loo_acc = float(scores[:, c_idx].mean())

        w = clf.coef_[0]
        norm = float(np.linalg.norm(w))
        direction = (w / norm).astype(np.float32) if norm > 0 else w.astype(np.float32)

        # Holdout accuracy if available
        holdout_acc: float | None = None
        n_holdout_pos = n_holdout_neg = 0
        if holdout is not None:
            pos_h = holdout["concept_to_examples"].get(cid, [])
            neg_h = holdout["concept_to_anti_examples"].get(cid, [])
            n_holdout_pos = len(pos_h)
            n_holdout_neg = len(neg_h)
            if n_holdout_pos + n_holdout_neg > 0:
                X_h = np.stack([text_to_h[ex["text"]][L] for ex in pos_h + neg_h], axis=0)
                y_h = np.array([1] * n_holdout_pos + [0] * n_holdout_neg, dtype=np.int32)
                holdout_acc = float(clf.score(X_h, y_h))

        directions[cid] = direction
        meta[cid] = {
            "layer": L,
            "n_train_pos": len(pos_train),
            "n_train_neg": len(neg_train),
            "n_holdout_pos": n_holdout_pos,
            "n_holdout_neg": n_holdout_neg,
            "chosen_C": chosen_C,
            "loo_acc": loo_acc,
            "holdout_acc": holdout_acc,
            "weight_norm": norm,
        }

        h_str = f" holdout={holdout_acc:.3f}" if holdout_acc is not None else ""
        print(
            f"      {cid:30s} L={L:2d}  LOO={loo_acc:.3f}{h_str}  "
            f"C={chosen_C:.3g}  ||w||={norm:.3g}  "
            f"n_train={len(pos_train)}/{len(neg_train)}",
            file=sys.stderr,
        )

    print(f"[5/5] Stacking B and writing artifacts", file=sys.stderr)
    B = np.stack([directions[c] for c in concept_ids], axis=0).astype(np.float32)
    layer_per_concept = np.array([layer_for_concept[c] for c in concept_ids], dtype=np.int32)
    is_hybrid = len(layers_used) > 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output,
        B=B,
        concept_ids=np.array(concept_ids, dtype=object),
        # `layer`: scalar default layer for backwards compat with consumers that
        # only know about a single-layer basis. For hybrid bases consumers should
        # read `layer_per_concept` instead.
        layer=np.int32(args.layer),
        layer_per_concept=layer_per_concept,
        layers_used=np.array(layers_used, dtype=np.int32),
        is_hybrid=np.bool_(is_hybrid),
        n_embd=np.int32(d_model),
        target_model=np.array(args.model, dtype=object),
        pooling=np.array("response_mean", dtype=object),
    )
    print(f"      B={B.shape} -> {args.output}  (hybrid={is_hybrid})", file=sys.stderr)

    meta_path = args.meta_output or args.output.with_name(args.output.stem + "_meta.json")
    meta_payload = {
        "target_model": args.model,
        "default_layer": args.layer,
        "layers_used": layers_used,
        "is_hybrid": is_hybrid,
        "d_model": d_model,
        "pooling": "response_mean",
        "concept_ids": concept_ids,
        "layer_per_concept": {cid: layer_for_concept[cid] for cid in concept_ids},
        "per_concept": meta,
    }
    meta_path.write_text(json.dumps(meta_payload, indent=2) + "\n")
    print(f"      wrote {meta_path}", file=sys.stderr)

    # Headline: how many concepts pass the plan's gate (LOO >= 0.85, holdout >= 0.75)?
    pass_loo = sum(1 for cid in concept_ids if meta[cid]["loo_acc"] >= 0.85)
    pass_h = sum(1 for cid in concept_ids if (meta[cid]["holdout_acc"] or 0) >= 0.75)
    print(f"\nGate check: {pass_loo}/{len(concept_ids)} concepts LOO≥0.85; "
          f"{pass_h}/{len(concept_ids)} holdout≥0.75 (target: 12/15 each).", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
