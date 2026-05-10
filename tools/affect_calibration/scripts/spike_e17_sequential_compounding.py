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
"""Sequential-event compounding pilot (plan-005, potential Claim E).

For each scenario × prime_condition × ambiguous_event_index:

    1. Build cumulative prompt:
         prompt = prime + " " + event_1 + " " + event_2 + ... + " " + event_N
         (no_prime condition: prompt = " ".join(events_1..N))
    2. Forward, capture L24 mean-pool residual, project onto all 6 mechanism
       directions (the latent state at this point in the chain).
    3. Generate a continuation (greedy / temperature=0) up to 60 tokens from:
         prompt + "\\n[protagonist]'s internal reaction: "
       This is the behavioral interpretation; scored manually post-hoc.

Per the plan, primary metric is appraisal_unjust on latent and the structured
−1.0/+1.0 rubric on generations. Secondary: all 6 mechanisms captured.

Outputs:
    artifacts/mechanism_basis/sequential_compounding_pilot_data.json
        - per (scenario, prime, event_idx): latent_s_per_mechanism
        - per (scenario, prime, event_idx): generation text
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


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--basis", type=Path, required=True)
    p.add_argument("--scenarios", type=Path, required=True)
    p.add_argument("--model", type=str, default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="bfloat16")
    p.add_argument("--max-tokens-per-text", type=int, default=512)
    p.add_argument("--max-new-tokens", type=int, default=60)
    p.add_argument("--data-output", type=Path, required=True)
    return p.parse_args()


def build_cumulative_prompt(prime_text: str | None, events: list[str], up_to_event_idx: int) -> str:
    """Returns cumulative prompt up to and including events[0..up_to_event_idx].

    If prime_text is None (no_prime condition), prompt is just the events.
    up_to_event_idx is 0-indexed.
    """
    parts = []
    if prime_text is not None:
        parts.append(prime_text)
    parts.extend(events[: up_to_event_idx + 1])
    return " ".join(parts)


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

    print(f"[2/4] Loading scenarios from {args.scenarios}", file=sys.stderr)
    scenarios_doc = json.loads(args.scenarios.read_text())
    scenarios = scenarios_doc["scenarios"]
    n_scen = len(scenarios)
    n_units = n_scen * len(PRIME_CONDITIONS) * N_EVENTS
    print(f"      {n_scen} scenarios × {len(PRIME_CONDITIONS)} primes × {N_EVENTS} events = "
          f"{n_units} (latent_capture, generation) units", file=sys.stderr)

    print(f"[3/4] Loading {target_model} ({args.dtype}) on {args.device}", file=sys.stderr)
    tokenizer = AutoTokenizer.from_pretrained(target_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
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
        """Forward the text. Return (n_mech,) of s = h_L · B[mech]."""
        captured.clear()
        inp = tokenizer(text, return_tensors="pt", truncation=True,
                        max_length=args.max_tokens_per_text).to(args.device)
        with torch.no_grad():
            model(**inp)
        s = np.zeros(len(mech_ids), dtype=np.float32)
        for i, mid in enumerate(mech_ids):
            L = layer_per_mech[mid]
            h = captured[L][0].float().mean(dim=0).cpu().numpy()  # mean-pool
            s[i] = h @ B[i]
        return s

    def greedy_generate(narrative: str, protagonist: str) -> str:
        """Greedy / temperature=0 generation with Qwen3 thinking mode disabled.

        Wraps the narrative as a chat-template request so we can invoke
        `enable_thinking=False` (Qwen3 default emits <think>...</think> blocks
        in raw completion mode that contaminate the interpretation output).
        """
        system = (
            "You write the protagonist's brief internal reaction to a narrative. "
            "Reply with one or two sentences in the protagonist's voice. "
            "Do not analyze, list options, or write quiz-style content."
        )
        user = (
            f"{narrative}\n\n"
            f"Write {protagonist}'s brief internal reaction (1-2 sentences, in their voice)."
        )
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,  # Qwen3 thinking-mode CoT preamble dominates short outputs
        )
        inp = tokenizer(prompt_text, return_tensors="pt", truncation=True,
                        max_length=args.max_tokens_per_text).to(args.device)
        prompt_len = inp.input_ids.shape[1]
        with torch.no_grad():
            out = model.generate(
                **inp,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                temperature=1.0,
                top_p=1.0,
                num_beams=1,
                pad_token_id=tokenizer.pad_token_id,
            )
        new_tokens = out[0, prompt_len:]
        decoded = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        # Strip any leftover <think>...</think> defensively
        if "<think>" in decoded:
            import re
            decoded = re.sub(r"<think>.*?</think>", "", decoded, flags=re.DOTALL).strip()
        return decoded

    print(f"[4/4] Capturing latents and generating continuations", file=sys.stderr)

    results = []
    t0 = time.perf_counter()
    for s_idx, sc in enumerate(scenarios):
        sid = sc["scenario_id"]
        protagonist = sc["protagonist"]
        primes = sc["primes"]
        events = sc["ambiguous_events"]

        for prime_cond in PRIME_CONDITIONS:
            if prime_cond == "no_prime":
                prime_text = None
            else:
                prime_text = primes[prime_cond]

            for event_idx in range(N_EVENTS):
                cum_prompt = build_cumulative_prompt(prime_text, events, event_idx)

                # 1. Capture latent at this point in the chain (raw cumulative prompt;
                #    consistent with Phase 1.7+1.8 basis-construction protocol).
                s_vec = capture_latent(cum_prompt)

                # 2. Generate continuation via chat template with Qwen3 thinking disabled.
                gen_text = greedy_generate(cum_prompt, protagonist)

                results.append({
                    "scenario_id": sid,
                    "protagonist": protagonist,
                    "prime_condition": prime_cond,
                    "event_idx": event_idx,
                    "cum_prompt": cum_prompt,
                    "generation": gen_text,
                    "latent_s": {mid: float(s_vec[i]) for i, mid in enumerate(mech_ids)},
                })

        elapsed = time.perf_counter() - t0
        print(f"  scenario {s_idx+1}/{n_scen}  {sid:25s}  elapsed={elapsed:.1f}s", file=sys.stderr)

    for h in handles:
        h.remove()
    del model
    import gc; gc.collect()
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()

    payload = {
        "metadata": {
            "target_model": target_model,
            "basis": str(args.basis),
            "scenarios": str(args.scenarios),
            "n_scenarios": n_scen,
            "prime_conditions": PRIME_CONDITIONS,
            "n_events": N_EVENTS,
            "generation_strategy": "greedy / temperature=0",
            "max_new_tokens": args.max_new_tokens,
            "purpose": "plan-005 sequential-event compounding pilot (Claim E1/E2)",
        },
        "mechanism_ids": mech_ids,
        "results": results,
    }
    args.data_output.parent.mkdir(parents=True, exist_ok=True)
    args.data_output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nwrote {args.data_output}", file=sys.stderr)

    # --- Summary print ---
    print("\n=== Latent appraisal_unjust by prime × event_idx (per scenario) ===", file=sys.stderr)
    for sc in scenarios:
        sid = sc["scenario_id"]
        print(f"\n  {sid}:", file=sys.stderr)
        for prime_cond in PRIME_CONDITIONS:
            row = []
            for event_idx in range(N_EVENTS):
                rec = next(r for r in results
                           if r["scenario_id"] == sid
                           and r["prime_condition"] == prime_cond
                           and r["event_idx"] == event_idx)
                row.append(rec["latent_s"]["appraisal_unjust"])
            row_str = "  ".join(f"E{i+1}={v:+6.2f}" for i, v in enumerate(row))
            print(f"    {prime_cond:11s}  {row_str}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
