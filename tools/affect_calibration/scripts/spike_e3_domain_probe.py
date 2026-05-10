#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "torch>=2.4",
#     "transformers>=4.46",
#     "numpy>=1.26",
#     "scikit-learn>=1.5",
# ]
# ///
"""Domain-matched probes — train V/A/D directions on driver-monologue responses.

Where the contrastive-pair probes (spike_e2) are trained on simple first-person
state declarations ("I feel content"), this trains on the actual driver
monologues we've generated and judged across personas/scenarios/α/methods.
The probe should learn the direction that maps V/A/D *in driver monologue
context*, not in generic affect declarations.

Pipeline:
    1. Aggregate every (system_prompt, question, response, V_net, A_net, D_net)
       tuple from the existing response + score catalogs.
    2. For each unique tuple, run the full sequence through the model and
       mean-pool the residual stream at the target layer over response tokens.
    3. Per axis, train RidgeCV (continuous regression) on residuals → axis_net.
    4. Coefficients → unit-normalized direction. Save .npz, logit-lens JSON.

Limitation: labels are Claude's own scores from earlier in this session.
Recursive self-judgement, but the only domain-matched labels we have without
re-judging via API. The probe captures "what Claude thinks V/A/D looks like
in driver monologue residuals" which is at least domain-matched.

Usage:
    uv run scripts/spike_e3_domain_probe.py --layer 24 \\
        --output-prefix artifacts/llm_directions/qwen3.5-9b-post_layer24_domain
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", default="Qwen/Qwen3.5-9B")
    p.add_argument("--layer", type=int, default=24)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="bfloat16")
    p.add_argument(
        "--data-root", type=Path,
        default=Path("artifacts/llm_directions"),
        help="Where the response/score catalogs live.",
    )
    p.add_argument("--output-prefix", type=Path, required=True)
    p.add_argument("--top-k-tokens", type=int, default=30)
    p.add_argument(
        "--alpha-cv",
        type=str, default="1e-2,1e-1,1,10,1e2,1e3,1e4",
        help="Comma-separated ridge regularization values for RidgeCV.",
    )
    return p.parse_args()


# Mapping: each source file -> (responses_path, scores_path, scoring_mode).
# - "by_id": scores keyed by response_id (one score record per response).
# - "by_label": scores keyed by attractor label; need a catalog to resolve.
SOURCES = [
    # (responses_file, scores_file, mode, [catalog_file_for_by_label])
    ("qwen3.5-9b-post_layer24_responses.json",
     "qwen3.5-9b-post_layer24_claude_scores.json", "by_id", None),
    ("qwen3.5-9b-post_layer24_npc_responses.json",
     "qwen3.5-9b-post_layer24_npc_claude_scores.json", "by_id", None),
    # SAE α-sweep: 1.0 already covered above (npc_responses.json), the rest by label
    ("qwen3.5-9b-post_layer24_npc_alpha1.5_responses.json",
     "alpha_sweep_unique_scores.json", "by_label", "alpha_sweep_response_catalog.json"),
    ("qwen3.5-9b-post_layer24_npc_alpha2.0_responses.json",
     "alpha_sweep_unique_scores.json", "by_label", "alpha_sweep_response_catalog.json"),
    ("qwen3.5-9b-post_layer24_npc_alpha3.0_responses.json",
     "alpha_sweep_unique_scores.json", "by_label", "alpha_sweep_response_catalog.json"),
    # Aggressive persona
    ("qwen3.5-9b-post_layer24_aggressive_alpha1.0_responses.json",
     "aggressive_unique_scores.json", "by_label", "aggressive_response_catalog.json"),
    ("qwen3.5-9b-post_layer24_aggressive_alpha3.0_responses.json",
     "aggressive_unique_scores.json", "by_label", "aggressive_response_catalog.json"),
    # Probe + hybrid α∈{1,3}
    ("qwen3.5-9b-post_layer24_probe_npc_alpha1.0_responses.json",
     "probe_vs_sae_unique_scores.json", "by_label", "probe_vs_sae_response_catalog.json"),
    ("qwen3.5-9b-post_layer24_probe_npc_alpha3.0_responses.json",
     "probe_vs_sae_unique_scores.json", "by_label", "probe_vs_sae_response_catalog.json"),
    ("qwen3.5-9b-post_layer24_hybrid_npc_alpha1.0_responses.json",
     "probe_vs_sae_unique_scores.json", "by_label", "probe_vs_sae_response_catalog.json"),
    ("qwen3.5-9b-post_layer24_hybrid_npc_alpha3.0_responses.json",
     "probe_vs_sae_unique_scores.json", "by_label", "probe_vs_sae_response_catalog.json"),
]


def load_dataset(data_root: Path) -> list[dict]:
    """Return a list of {system_prompt, question, response, V_net, A_net, D_net,
    source} dicts. Deduplicates by (system_prompt, question, response)."""
    rows: dict[tuple[str, str, str], dict] = {}

    for entry in SOURCES:
        responses_file, scores_file, mode, catalog_file = entry
        rp = data_root / responses_file
        sp = data_root / scores_file
        if not rp.exists() or not sp.exists():
            print(f"  skip (missing): {responses_file}", file=sys.stderr)
            continue

        responses_data = json.loads(rp.read_text())
        scores_data = json.loads(sp.read_text())
        meta = responses_data["metadata"]
        sys_prompt = meta.get("system_prompt", "")

        if mode == "by_id":
            scores_by_id = {s["response_id"]: s for s in scores_data["scores"]}
            for r in responses_data["responses"]:
                key = (sys_prompt, r["probe_question"], r["response"])
                if key in rows:
                    continue
                s = scores_by_id.get(r["response_id"])
                if s is None:
                    continue
                # by_id score is for the axis it tested; we only have axis-specific
                # (pos, neg). Build per-axis record and merge across siblings.
                axis = r["axis"]
                rows.setdefault(key, {
                    "system_prompt": sys_prompt, "question": r["probe_question"],
                    "response": r["response"], "V_net": None, "A_net": None, "D_net": None,
                    "sources": [],
                })
                rows[key][f"{axis}_net"] = s["net"]
                rows[key]["sources"].append(responses_file)

        elif mode == "by_label":
            cp = data_root / catalog_file
            if not cp.exists():
                print(f"  skip (no catalog): {catalog_file}", file=sys.stderr)
                continue
            catalog = json.loads(cp.read_text())
            # Build text -> label map
            text_to_label = {}
            for pid_entries in catalog["catalog"].values():
                for entry_d in pid_entries:
                    text_to_label[entry_d["text"]] = entry_d["label"]

            for r in responses_data["responses"]:
                label = text_to_label.get(r["response"])
                if label is None:
                    continue
                s = scores_data["scores"].get(label)
                if s is None:
                    continue
                key = (sys_prompt, r["probe_question"], r["response"])
                axis = r["axis"]
                rows.setdefault(key, {
                    "system_prompt": sys_prompt, "question": r["probe_question"],
                    "response": r["response"], "V_net": None, "A_net": None, "D_net": None,
                    "sources": [],
                })
                rows[key][f"{axis}_net"] = s[f"{axis}_pos"] - s[f"{axis}_neg"]
                rows[key]["sources"].append(responses_file)

    # Filter to rows with at least one axis labeled
    return [
        v for v in rows.values()
        if any(v[f"{a}_net"] is not None for a in ("V", "A", "D"))
    ]


def main() -> int:
    args = parse_args()

    print(f"[1/5] Aggregating labeled corpus from {args.data_root}", file=sys.stderr)
    corpus = load_dataset(args.data_root)
    print(f"      {len(corpus)} unique (sys, question, response) tuples", file=sys.stderr)
    if len(corpus) < 30:
        print("error: too few examples", file=sys.stderr)
        return 2
    counts = {a: sum(1 for r in corpus if r[f"{a}_net"] is not None) for a in ("V", "A", "D")}
    print(f"      labeled per axis: {counts}", file=sys.stderr)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    DTYPE = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[args.dtype]

    print(f"[2/5] Loading {args.model} ({args.dtype}) on {args.device}", file=sys.stderr)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = (
        AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=DTYPE)
        .to(args.device).eval()
    )
    n_layers = int(model.config.num_hidden_layers)
    d_model = int(model.config.hidden_size)
    if not (0 <= args.layer < n_layers):
        print(f"error: layer out of range", file=sys.stderr); return 2

    captured: dict = {}
    def hook(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        captured["h"] = h.detach()

    handle = model.model.layers[args.layer].register_forward_hook(hook)

    print(f"[3/5] Extracting layer-{args.layer} residuals (response_mean pool)", file=sys.stderr)
    X_rows: list[np.ndarray] = []
    keep_idx: list[int] = []
    for i, row in enumerate(corpus):
        try:
            messages = []
            if row["system_prompt"]:
                messages.append({"role": "system", "content": row["system_prompt"]})
            messages.append({"role": "user", "content": row["question"]})
            try:
                prompt_text = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
                )
            except TypeError:
                prompt_text = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True,
                )
            full_text = prompt_text + row["response"]

            prompt_ids = tokenizer(prompt_text, return_tensors="pt").input_ids
            full_ids = tokenizer(full_text, return_tensors="pt").input_ids.to(args.device)
            n_prompt = int(prompt_ids.shape[1])

            with torch.no_grad():
                model(full_ids)
            h = captured["h"][0]                       # (T, d_model)
            response_h = h[n_prompt:]                  # response tokens only
            if response_h.shape[0] < 1:
                continue
            pooled = response_h.float().mean(dim=0).cpu().numpy()
            X_rows.append(pooled)
            keep_idx.append(i)
        except Exception as e:
            print(f"  warn: row {i} failed ({e})", file=sys.stderr)
            continue
        if (i + 1) % 25 == 0:
            print(f"    progress: {i+1}/{len(corpus)}", file=sys.stderr)

    handle.remove()
    if len(X_rows) < 30:
        print("error: insufficient extracted rows", file=sys.stderr); return 2
    X = np.stack(X_rows, axis=0)              # (n, d_model)
    kept = [corpus[i] for i in keep_idx]
    print(f"      X={X.shape}", file=sys.stderr)

    print(f"[4/5] Fitting Ridge regressions per axis", file=sys.stderr)
    from sklearn.linear_model import RidgeCV
    from sklearn.metrics import r2_score
    from sklearn.model_selection import KFold

    alphas_cv = [float(a) for a in args.alpha_cv.split(",")]
    AXES = ("V", "A", "D")
    probe_directions: dict[str, np.ndarray] = {}
    probe_meta: dict[str, dict] = {}
    for axis in AXES:
        idx = [k for k, r in enumerate(kept) if r[f"{axis}_net"] is not None]
        Xa = X[idx]
        ya = np.array([kept[k][f"{axis}_net"] for k in idx], dtype=np.float32)

        # 5-fold CV via sklearn KFold (deterministic)
        cv = KFold(n_splits=5, shuffle=True, random_state=0)
        ridge = RidgeCV(alphas=alphas_cv, cv=cv, scoring="r2").fit(Xa, ya)
        # Out-of-fold R^2 estimate via a separate manual CV pass (RidgeCV stores best alpha)
        from sklearn.linear_model import Ridge
        from sklearn.model_selection import cross_val_predict
        y_pred = cross_val_predict(Ridge(alpha=ridge.alpha_), Xa, ya, cv=cv)
        r2_cv = float(r2_score(ya, y_pred))

        coef = ridge.coef_.astype(np.float32)
        norm = float(np.linalg.norm(coef))
        direction = (coef / norm).astype(np.float32) if norm > 0 else coef
        probe_directions[axis] = direction
        probe_meta[axis] = {
            "n_samples": int(Xa.shape[0]),
            "best_alpha": float(ridge.alpha_),
            "raw_coef_norm": norm,
            "cv_r2": r2_cv,
            "y_mean": float(ya.mean()),
            "y_std": float(ya.std()),
        }
        print(
            f"      {axis}: n={Xa.shape[0]}  α={ridge.alpha_:.3g}  "
            f"||w||={norm:.3g}  CV R²={r2_cv:+.3f}  y∈[{ya.min():.0f},{ya.max():.0f}]",
            file=sys.stderr,
        )

    # Save direction npz
    print(f"[5/5] Writing artifacts", file=sys.stderr)
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    D_probe = np.stack([probe_directions[a] for a in AXES], axis=0)
    npz_path = args.output_prefix.with_name(args.output_prefix.name + ".npz")
    np.savez(
        npz_path,
        D=D_probe,
        n_embd=np.int32(d_model),
        layer=np.int32(args.layer),
        axes=np.array(list(AXES), dtype=object),
        pooling=np.array("ridge_response_mean_domain", dtype=object),
        target_model=np.array(args.model, dtype=object),
    )
    print(f"      wrote {npz_path}", file=sys.stderr)

    # Logit-lens
    W_U = model.lm_head.weight.detach().to(dtype=torch.float32, device="cpu").numpy()
    del model
    logit_lens = {}
    for i, axis in enumerate(AXES):
        logits = W_U @ D_probe[i]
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

    summary = {
        "target_model": args.model,
        "layer": args.layer,
        "d_model": d_model,
        "corpus_size_total": len(corpus),
        "corpus_size_used": len(kept),
        "probe_meta": probe_meta,
        "logit_lens": logit_lens,
    }
    summary_path = args.output_prefix.with_name(args.output_prefix.name + "_logit_lens.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"      wrote {summary_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
