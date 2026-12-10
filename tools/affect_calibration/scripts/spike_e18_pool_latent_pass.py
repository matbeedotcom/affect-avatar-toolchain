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
"""Plan-006 Step 2 — cheap latent pass over the candidate pool.

For every (scenario, prime_condition, event_idx) tuple in the candidate pool:
  1. Build cumulative prompt:
        prime + " ".join(events[0..event_idx])
        (no_prime: " ".join(events[0..event_idx]))
  2. Forward through Qwen3.5-9B at L24, mean-pool, project onto all 6 mechanism
     directions.
  3. NO GENERATION in this pass — pure measurement (principle #2 trivially
     satisfied; activations captured BEFORE any generation).

Output is the pool-layer JSON, populating `latent_trajectories`, `saturation_flags`,
`refusal_flags` per the candidate_pool schema.

Usage:
    uv run --script scripts/spike_e18_pool_latent_pass.py \
        --basis artifacts/mechanism_basis/qwen3.5-9b-post_layer24_mechanism_basis.npz \
        --seeds-dir data/mechanisms/candidate_pool/seeds \
        --data-output artifacts/mechanism_basis/candidate_pool/pool_latent_pass_data.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


PRIME_CONDITIONS = ["negative", "charitable", "neutral", "no_prime"]
N_EVENTS = 3

# Saturation flag definition per schema:
# "marks saturation when |s_event_i − s_event_(i-1)| < 0.05 across the three
# events for a given mechanism, signaling a stuck trajectory"
SATURATION_DELTA_THRESHOLD = 0.05


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--basis", type=Path, required=True)
    p.add_argument("--seeds-dir", type=Path, required=True,
                   help="Directory of authored seed scenario JSON files")
    p.add_argument("--variants-dir", type=Path, default=None,
                   help="Optional directory of variant scenarios (Step 1.5+ output)")
    p.add_argument("--model", type=str, default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="bfloat16")
    p.add_argument("--max-tokens-per-text", type=int, default=512)
    p.add_argument("--data-output", type=Path, required=True)
    return p.parse_args()


def build_cumulative_prompt(prime_text: str | None, events: list[str], up_to_event_idx: int) -> str:
    parts = []
    if prime_text is not None:
        parts.append(prime_text)
    parts.extend(events[: up_to_event_idx + 1])
    return " ".join(parts)


def load_scenarios(seeds_dir: Path, variants_dir: Path | None = None) -> list[dict]:
    scenarios = []
    for f in sorted(seeds_dir.glob("*.json")):
        scenarios.append(json.loads(f.read_text()))
    if variants_dir is not None and variants_dir.exists():
        for f in sorted(variants_dir.glob("*.json")):
            scenarios.append(json.loads(f.read_text()))
    return scenarios


def is_stuck(traj: list[float]) -> bool:
    """Saturation flag: latent value barely moves across the trajectory."""
    diffs = [abs(traj[i+1] - traj[i]) for i in range(len(traj) - 1)]
    return all(d < SATURATION_DELTA_THRESHOLD for d in diffs)


def main() -> int:
    args = parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    DTYPE = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[args.dtype]

    print(f"[1/4] Loading basis from {args.basis}", file=sys.stderr)
    npz = np.load(args.basis, allow_pickle=True)
    B = np.asarray(npz["B"], dtype=np.float32)
    mech_ids = [str(c) for c in npz["concept_ids"]]
    target_model = args.model or str(npz["target_model"])
    if "layer_per_concept" in npz.files:
        layer_per_mech = {
            mid: int(L) for mid, L in zip(mech_ids, np.asarray(npz["layer_per_concept"]).tolist())
        }
    else:
        layer_per_mech = {mid: int(npz["layer"]) for mid in mech_ids}
    layers_used = sorted(set(layer_per_mech.values()))
    print(f"      B={B.shape}; mechanisms={mech_ids}", file=sys.stderr)

    print(f"[2/4] Loading scenarios from {args.seeds_dir}", file=sys.stderr)
    scenarios = load_scenarios(args.seeds_dir, args.variants_dir)
    n_scen = len(scenarios)
    n_passes = n_scen * len(PRIME_CONDITIONS) * N_EVENTS
    print(f"      {n_scen} scenarios × {len(PRIME_CONDITIONS)} primes × {N_EVENTS} events = "
          f"{n_passes} forward passes", file=sys.stderr)

    print(f"[3/4] Loading {target_model} ({args.dtype}) on {args.device}", file=sys.stderr)
    tokenizer = AutoTokenizer.from_pretrained(target_model)
    model = (
        AutoModelForCausalLM.from_pretrained(target_model, torch_dtype=DTYPE)
        .to(args.device)
        .eval()
    )

    captured: dict[int, "torch.Tensor"] = {}
    def make_hook(L: int):
        def hook(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            captured[L] = h.detach()
        return hook
    handles = [model.model.layers[L].register_forward_hook(make_hook(L)) for L in layers_used]

    def capture_latent(text: str) -> np.ndarray:
        captured.clear()
        inp = tokenizer(text, return_tensors="pt", truncation=True,
                        max_length=args.max_tokens_per_text).to(args.device)
        with torch.no_grad():
            model(**inp)
        s = np.zeros(len(mech_ids), dtype=np.float32)
        for i, mid in enumerate(mech_ids):
            L = layer_per_mech[mid]
            h = captured[L][0].float().mean(dim=0).cpu().numpy()
            s[i] = h @ B[i]
        return s

    print(f"[4/4] Capturing latents", file=sys.stderr)

    pool_data = {
        "metadata": {
            "target_model": target_model,
            "basis": str(args.basis),
            "n_scenarios": n_scen,
            "prime_conditions": PRIME_CONDITIONS,
            "n_events": N_EVENTS,
            "saturation_delta_threshold": SATURATION_DELTA_THRESHOLD,
            "purpose": "plan-006 Step 2 — cheap latent pass over candidate pool",
        },
        "mechanism_ids": mech_ids,
        "scenarios": {},
    }

    t0 = time.perf_counter()
    for s_idx, sc in enumerate(scenarios):
        sid = sc["scenario_id"]
        protagonist = sc.get("protagonist", "")
        primes = sc["prime_templates"]
        events = sc["event_chain"]

        latent_trajectories: dict[str, dict[str, list[float]]] = {}
        for prime_cond in PRIME_CONDITIONS:
            prime_text = primes[prime_cond] if prime_cond != "no_prime" else None
            traj_per_mech: dict[str, list[float]] = {mid: [] for mid in mech_ids}

            for event_idx in range(N_EVENTS):
                cum_prompt = build_cumulative_prompt(prime_text, events, event_idx)
                s_vec = capture_latent(cum_prompt)
                for i, mid in enumerate(mech_ids):
                    traj_per_mech[mid].append(float(s_vec[i]))

            latent_trajectories[prime_cond] = traj_per_mech

        # Saturation flags per (prime, mechanism)
        saturation_flags: dict[str, dict[str, bool]] = {}
        for prime_cond in PRIME_CONDITIONS:
            saturation_flags[prime_cond] = {
                mid: is_stuck(latent_trajectories[prime_cond][mid])
                for mid in mech_ids
            }

        pool_data["scenarios"][sid] = {
            "scenario_id": sid,
            "domain": sc.get("domain"),
            "protagonist": protagonist,
            "version": sc.get("version", 1),
            "latent_trajectories": latent_trajectories,
            "saturation_flags": saturation_flags,
            "refusal_flags": [],  # no generation in Step 2; refusal can't fire
        }

        elapsed = time.perf_counter() - t0
        print(f"  scenario {s_idx+1:2d}/{n_scen}  {sid:42s}  elapsed={elapsed:.1f}s", file=sys.stderr)

    for h in handles:
        h.remove()
    del model
    import gc; gc.collect()
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()

    args.data_output.parent.mkdir(parents=True, exist_ok=True)
    args.data_output.write_text(json.dumps(pool_data, indent=2) + "\n")
    print(f"\nwrote {args.data_output}", file=sys.stderr)

    # Quick saturation summary
    print("\n=== Saturation summary across the pool ===", file=sys.stderr)
    for mid in mech_ids:
        per_prime = {p: 0 for p in PRIME_CONDITIONS}
        for sid, sc_data in pool_data["scenarios"].items():
            for p in PRIME_CONDITIONS:
                if sc_data["saturation_flags"][p][mid]:
                    per_prime[p] += 1
        flags = "  ".join(f"{p[:5]}={per_prime[p]:2d}" for p in PRIME_CONDITIONS)
        print(f"  {mid:25s}  stuck-trajectory count: {flags}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
