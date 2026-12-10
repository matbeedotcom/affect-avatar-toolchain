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
"""Coverage / sparsity / persona-separability report for concept basis B.

For each unique response in the calm and aggressive catalogs:
  h = mean-pool of layer-{L} residual stream over the response tokens
  s = projection coefficients onto B (least-squares; B may be non-orthogonal)
  reconstructed h_hat = s @ B

Reports:
  - Variance accounted for: 1 - ||H - H_hat||_F^2 / ||H - mean(H)||_F^2
  - Sparsity: per-response, count of concepts with |z(s_i)| > 1 (z-scored per concept)
  - Per-concept activation rate: fraction of responses where this concept's s_i z>1
  - Persona separability: silhouette score of S vectors by persona label

Outputs:
    artifacts/concept_basis/basis_coverage_report.md
    artifacts/concept_basis/basis_coverage_data.json (raw S, statistics)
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
    p.add_argument("--basis", type=Path, required=True)
    p.add_argument("--calm-catalog", type=Path, required=True)
    p.add_argument("--aggressive-catalog", type=Path, default=None)
    p.add_argument("--model", type=str, default=None,
                   help="HF id; defaults to npz['target_model'].")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="bfloat16")
    p.add_argument("--max-tokens-per-text", type=int, default=256)
    p.add_argument("--report-output", type=Path, default=None)
    p.add_argument("--data-output", type=Path, default=None)
    p.add_argument("--active-z-thresh", type=float, default=1.0,
                   help="|z(s_i)| threshold to count concept i as active per response.")
    return p.parse_args()


def load_catalog_responses(path: Path, persona_tag: str) -> dict[str, tuple[str, str]]:
    """label -> (text, persona). Dedups by label."""
    if path is None or not path.exists():
        return {}
    d = json.loads(path.read_text())
    out: dict[str, tuple[str, str]] = {}
    for r in d["rows"]:
        if r["label"] not in out:
            out[r["label"]] = (r["response"], persona_tag)
    return out


def main() -> int:
    args = parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from sklearn.metrics import silhouette_score

    DTYPE = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[args.dtype]

    print(f"[1/5] Loading basis from {args.basis}", file=sys.stderr)
    npz = np.load(args.basis, allow_pickle=True)
    B = np.asarray(npz["B"], dtype=np.float32)  # (N, d)
    concept_ids = [str(c) for c in npz["concept_ids"]]
    default_layer = int(npz["layer"])
    target_model = args.model or str(npz["target_model"])
    pooling = str(npz["pooling"]) if "pooling" in npz.files else "response_mean"
    is_hybrid = bool(npz["is_hybrid"]) if "is_hybrid" in npz.files else False
    if "layer_per_concept" in npz.files:
        layer_per_concept = np.asarray(npz["layer_per_concept"], dtype=np.int32).tolist()
    else:
        layer_per_concept = [default_layer] * len(concept_ids)
    layers_used = sorted(set(layer_per_concept))
    n_concepts, d_model = B.shape
    print(f"      B={B.shape} default_layer={default_layer} is_hybrid={is_hybrid}", file=sys.stderr)
    if is_hybrid:
        print(f"      layers used: {layers_used}", file=sys.stderr)
        for i, cid in enumerate(concept_ids):
            if layer_per_concept[i] != default_layer:
                print(f"        override: {cid} -> L{layer_per_concept[i]}", file=sys.stderr)
    print(f"      model: {target_model}", file=sys.stderr)

    print(f"[2/5] Loading catalogs", file=sys.stderr)
    catalog = {}
    catalog.update(load_catalog_responses(args.calm_catalog, "calm_commuter"))
    if args.aggressive_catalog is None:
        guess = args.calm_catalog.with_name("aggressive_response_catalog.json")
        if guess.exists():
            args.aggressive_catalog = guess
    catalog.update(load_catalog_responses(args.aggressive_catalog, "aggressive_late"))
    print(f"      {len(catalog)} unique responses (calm + aggressive)", file=sys.stderr)

    labels = sorted(catalog.keys())
    texts = [catalog[lbl][0] for lbl in labels]
    personas = [catalog[lbl][1] for lbl in labels]

    print(f"[3/5] Loading {target_model} ({args.dtype}) on {args.device}", file=sys.stderr)
    tokenizer = AutoTokenizer.from_pretrained(target_model)
    model = (
        AutoModelForCausalLM.from_pretrained(target_model, torch_dtype=DTYPE)
        .to(args.device)
        .eval()
    )

    print(f"[4/5] Capturing response-mean residuals at layers {layers_used}", file=sys.stderr)
    captured: dict[int, "torch.Tensor"] = {}

    def make_hook(L: int):
        def hook(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            captured[L] = h.detach()
        return hook

    handles = [model.model.layers[L].register_forward_hook(make_hook(L)) for L in layers_used]
    # H_per_layer[L] = (M, d) mean-pool residuals
    H_per_layer: dict[int, np.ndarray] = {L: np.zeros((len(texts), d_model), dtype=np.float32) for L in layers_used}
    t0 = time.perf_counter()
    try:
        for i, text in enumerate(texts):
            inp = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=args.max_tokens_per_text,
            ).to(args.device)
            with torch.no_grad():
                model(**inp)
            for L in layers_used:
                H_per_layer[L][i] = captured[L][0].float().mean(dim=0).cpu().numpy()
            if (i + 1) % 50 == 0 or i == len(texts) - 1:
                print(f"      [{i+1}/{len(texts)}] elapsed={time.perf_counter()-t0:.1f}s", file=sys.stderr)
    finally:
        for h in handles:
            h.remove()
    del model
    import gc; gc.collect()
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()

    print(f"[5/5] Projecting per-concept at each row's native layer", file=sys.stderr)
    # For hybrid bases each row B[i] was trained on layer L_i residuals.
    # Project at the native layer: s[m, i] = H[L_i][m] · B[i].
    # This avoids cross-layer inner products which have no clean interpretation.
    M = len(texts)
    S = np.zeros((M, n_concepts), dtype=np.float32)
    for i, L_i in enumerate(layer_per_concept):
        S[:, i] = H_per_layer[L_i] @ B[i]

    # Variance accounted: compute per-layer subspace independently, then aggregate.
    # For each layer L used in B, solve least-squares for the rows of B at that layer:
    #   H[L] ≈ S_L @ B_L  with B_L = sub-block of B for concepts at layer L.
    # variance_per_layer[L] = 1 - ||H[L] - H_hat[L]||_F^2 / ||H[L]_centered||_F^2
    variance_per_layer: dict[int, float] = {}
    for L in layers_used:
        idxs = [i for i, Li in enumerate(layer_per_concept) if Li == L]
        B_L = B[idxs]                                              # (n_L, d)
        BBT_L = B_L @ B_L.T
        BBT_L_inv = np.linalg.pinv(BBT_L.astype(np.float64)).astype(np.float32)
        H_L = H_per_layer[L]                                       # (M, d)
        S_L = H_L @ B_L.T @ BBT_L_inv                              # (M, n_L)
        H_hat_L = S_L @ B_L                                         # (M, d)
        H_L_c = H_L - H_L.mean(axis=0, keepdims=True)
        H_hat_L_c = H_hat_L - H_hat_L.mean(axis=0, keepdims=True)
        resid = H_L_c - H_hat_L_c
        tot = float(np.sum(H_L_c ** 2))
        rsd = float(np.sum(resid ** 2))
        variance_per_layer[L] = 1.0 - rsd / max(tot, 1e-12)

    # Headline variance: weighted average of per-layer variance by number of rows at that layer.
    variance_accounted = float(
        sum(variance_per_layer[L] * sum(1 for Li in layer_per_concept if Li == L)
            for L in layers_used) / n_concepts
    )

    # Z-score each column of S (per concept) over the response set, then count active per response.
    S_mu = S.mean(axis=0, keepdims=True)
    S_sigma = S.std(axis=0, keepdims=True) + 1e-12
    Z = (S - S_mu) / S_sigma
    active_mask = np.abs(Z) > args.active_z_thresh
    active_per_response = active_mask.sum(axis=1)  # (M,)
    activation_rate_per_concept = active_mask.mean(axis=0)  # (N,)

    # Top-3 activation rate per concept (concept is "in top-3 by |z|" for response m)
    top3_indices = np.argsort(-np.abs(Z), axis=1)[:, :3]  # (M, 3)
    top3_count = np.zeros(n_concepts, dtype=np.int32)
    for row in top3_indices:
        for j in row:
            top3_count[j] += 1
    top3_rate = top3_count / len(texts)

    # Persona separability: silhouette score of S by persona
    persona_arr = np.array(personas)
    unique_personas = np.unique(persona_arr)
    sil_score = float("nan")
    if len(unique_personas) >= 2:
        # silhouette needs at least 2 labels with > 1 sample each
        sil_score = float(silhouette_score(S, persona_arr))

    # Per-persona means on Z (which concepts are over-active in each persona)
    persona_means = {}
    for p in unique_personas:
        mask = persona_arr == p
        persona_means[p] = Z[mask].mean(axis=0).tolist()

    # ============================================================
    # Write JSON data dump
    # ============================================================
    # Filename suffix encodes the basis stem so v1 vs hybrid don't clobber.
    data_path = args.data_output or args.basis.with_name(args.basis.stem + "_coverage_data.json")
    data_payload = {
        "target_model": target_model,
        "default_layer": default_layer,
        "is_hybrid": is_hybrid,
        "layers_used": layers_used,
        "layer_per_concept": dict(zip(concept_ids, layer_per_concept)),
        "pooling": pooling,
        "concept_ids": concept_ids,
        "n_responses": len(texts),
        "personas": personas,
        "labels": labels,
        "S": S.tolist(),
        "Z": Z.tolist(),
        "variance_accounted": variance_accounted,
        "variance_per_layer": {str(L): variance_per_layer[L] for L in layers_used},
        "active_z_thresh": args.active_z_thresh,
        "active_per_response": active_per_response.tolist(),
        "activation_rate_per_concept": activation_rate_per_concept.tolist(),
        "top3_rate_per_concept": top3_rate.tolist(),
        "silhouette_persona": sil_score,
        "persona_mean_z": persona_means,
    }
    data_path.write_text(json.dumps(data_payload, indent=2) + "\n")
    print(f"\nwrote {data_path}", file=sys.stderr)

    # ============================================================
    # Write markdown report
    # ============================================================
    report_path = args.report_output or args.basis.with_name(args.basis.stem + "_coverage_report.md")

    lines = []
    lines.append("# Concept basis coverage report")
    lines.append("")
    lines.append(f"**Source:** `{args.basis.name}`  ")
    if is_hybrid:
        layer_overrides = ", ".join(
            f"{cid}@L{l}"
            for cid, l in zip(concept_ids, layer_per_concept)
            if l != default_layer
        )
        lines.append(f"**Layer (default):** {default_layer} (hybrid; overrides: {layer_overrides})  ")
    else:
        lines.append(f"**Layer:** {default_layer}  ")
    lines.append(f"**Model:** {target_model}  ")
    lines.append(f"**Pooling:** {pooling}  ")
    lines.append(f"**Responses analyzed:** {len(texts)} (calm={sum(1 for p in personas if p == 'calm_commuter')}, aggressive={sum(1 for p in personas if p == 'aggressive_late')})")
    lines.append("")

    lines.append("## Variance accounted for")
    lines.append("")
    if is_hybrid:
        lines.append(f"- Aggregate (rows-weighted): **{variance_accounted*100:.1f}%** of activation variance captured.")
        lines.append("")
        lines.append("Per-layer breakdown:")
        lines.append("")
        lines.append("| layer | n_rows | variance accounted |")
        lines.append("|---:|---:|---:|")
        for L in layers_used:
            n_rows = sum(1 for Li in layer_per_concept if Li == L)
            lines.append(f"| {L} | {n_rows} | {variance_per_layer[L]*100:.1f}% |")
    else:
        lines.append(f"- **{variance_accounted*100:.1f}%** of activation variance captured by rank-{n_concepts} projection onto B.")
    lines.append(f"- Plan-001 acceptance criterion 4: **≥ 60%** → **{'PASS' if variance_accounted >= 0.60 else 'FAIL'}**")
    lines.append("")

    lines.append(f"## Sparsity (|z(s_i)| > {args.active_z_thresh})")
    lines.append("")
    lines.append(f"- Mean active concepts per response: **{active_per_response.mean():.2f}**")
    lines.append(f"- Median: {np.median(active_per_response):.0f}; min: {active_per_response.min()}; max: {active_per_response.max()}")
    lines.append(f"- Plan-001 acceptance criterion 5: mean ∈ **[2, 5]** → **{'PASS' if 2 <= active_per_response.mean() <= 5 else 'FAIL'}**")
    lines.append("")
    # Histogram of active counts
    hist = np.bincount(active_per_response, minlength=n_concepts + 1)
    lines.append("| #active | count |")
    lines.append("|---:|---:|")
    for k, c in enumerate(hist):
        if c > 0:
            lines.append(f"| {k} | {int(c)} |")
    lines.append("")

    lines.append("## Per-concept activation rate")
    lines.append("")
    lines.append("| concept | active rate (|z|>1) | top-3 rate |")
    lines.append("|---|---:|---:|")
    for i, cid in enumerate(concept_ids):
        lines.append(f"| {cid} | {activation_rate_per_concept[i]*100:.1f}% | {top3_rate[i]*100:.1f}% |")
    lines.append("")

    lines.append("## Persona separability")
    lines.append("")
    lines.append(f"- Silhouette(S, persona): **{sil_score:.3f}**")
    lines.append(f"- Plan-001 acceptance criterion 6: **≥ 0.30** → **{'PASS' if sil_score >= 0.30 else 'FAIL'}**")
    lines.append("")
    lines.append("Per-persona mean z-score per concept (positive = persona over-activates this concept):")
    lines.append("")
    if "calm_commuter" in persona_means and "aggressive_late" in persona_means:
        calm = np.array(persona_means["calm_commuter"])
        agg = np.array(persona_means["aggressive_late"])
        delta = agg - calm  # positive = aggressive higher
        order = np.argsort(-delta)  # most aggressive-leaning first
        lines.append("| concept | calm mean z | aggressive mean z | Δ (agg − calm) |")
        lines.append("|---|---:|---:|---:|")
        for i in order:
            lines.append(f"| {concept_ids[i]} | {calm[i]:+.2f} | {agg[i]:+.2f} | {delta[i]:+.2f} |")
        lines.append("")

    lines.append("## Plan-001 Phase 1 acceptance summary")
    lines.append("")
    lines.append("| # | criterion | status |")
    lines.append("|---:|---|---|")
    lines.append(f"| 1 | Probe quality (12/15 LOO≥0.85, 15/15 holdout≥0.75) | **PASS** (see basis_meta.json) |")
    lines.append(f"| 2 | Logit-lens semantic coherence (12/15 clean) | **MARGINAL** (9/15 clean — see basis_logit_lens_hand_inspection.md) |")
    lines.append(f"| 3 | Pairwise cosines (≤2 pairs >0.7, none >0.85) | **PASS** (0 pairs >0.7) |")
    lines.append(f"| 4 | Variance accounted ≥60% | **{'PASS' if variance_accounted >= 0.60 else 'FAIL'}** ({variance_accounted*100:.1f}%) |")
    lines.append(f"| 5 | Sparsity mean ∈ [2,5] | **{'PASS' if 2 <= active_per_response.mean() <= 5 else 'FAIL'}** ({active_per_response.mean():.2f}) |")
    lines.append(f"| 6 | Persona silhouette ≥0.30 | **{'PASS' if sil_score >= 0.30 else 'FAIL'}** ({sil_score:.3f}) |")
    lines.append("")

    report_path.write_text("\n".join(lines) + "\n")
    print(f"wrote {report_path}", file=sys.stderr)

    # Console summary
    print(f"\nSummary:", file=sys.stderr)
    print(f"  variance accounted: {variance_accounted*100:.1f}% (gate ≥60%)", file=sys.stderr)
    print(f"  mean active concepts/response: {active_per_response.mean():.2f} (gate ∈ [2,5])", file=sys.stderr)
    print(f"  persona silhouette: {sil_score:.3f} (gate ≥0.30)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
