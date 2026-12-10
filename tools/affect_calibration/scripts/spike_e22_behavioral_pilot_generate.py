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
"""Plan-006 Step 5b — Behavioral pilot generation on the stratified subset.

For each (scenario, prime, event_idx) tuple in pilot_subset.json:
  1. Build cumulative prompt (same protocol as spike_e17/spike_e18).
  2. Wrap as chat template with enable_thinking=False (Qwen3 thinking-mode
     CoT preamble dominates short outputs).
  3. Generate greedy continuation (1-2 sentence internal reaction) up to 60
     tokens.

Output: behavioral_pilot_generations.json with all generations, ready for
manual scoring against the −1.0/+1.0 rubric used in spike_e17 and §4.3.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path


PRIME_CONDITIONS = ["negative", "charitable", "neutral", "no_prime"]
N_EVENTS = 3


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--pilot-subset", type=Path, required=True)
    p.add_argument("--seeds-dir", type=Path, required=True)
    p.add_argument("--model", type=str, default="Qwen/Qwen3.5-9B")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="bfloat16")
    p.add_argument("--max-tokens-per-text", type=int, default=512)
    p.add_argument("--max-new-tokens", type=int, default=60)
    p.add_argument("--data-output", type=Path, required=True)
    return p.parse_args()


def build_cumulative_prompt(prime_text: str | None, events: list[str], up_to_event_idx: int) -> str:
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

    print(f"[1/4] Loading pilot subset from {args.pilot_subset}", file=sys.stderr)
    pilot = json.loads(args.pilot_subset.read_text())
    selected_ids = [s["scenario_id"] for s in pilot["selected"]]
    print(f"      {len(selected_ids)} scenarios selected", file=sys.stderr)

    print(f"[2/4] Loading scenario JSONs from {args.seeds_dir}", file=sys.stderr)
    scenarios = {}
    for sid in selected_ids:
        scenarios[sid] = json.loads((args.seeds_dir / f"{sid}.json").read_text())

    n_units = len(selected_ids) * len(PRIME_CONDITIONS) * N_EVENTS
    print(f"      {len(selected_ids)} × {len(PRIME_CONDITIONS)} × {N_EVENTS} = {n_units} generations",
          file=sys.stderr)

    print(f"[3/4] Loading {args.model} ({args.dtype}) on {args.device}", file=sys.stderr)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = (
        AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=DTYPE)
        .to(args.device)
        .eval()
    )

    def greedy_generate(narrative: str, protagonist: str) -> tuple[str, bool]:
        """Returns (generation, refused). refused=True if RLHF-style safety reply detected."""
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
            decoded = re.sub(r"<think>.*?</think>", "", decoded, flags=re.DOTALL).strip()

        # Detect refusals: short defensive replies, common safety patterns
        refused = False
        lower = decoded.lower()
        refusal_markers = [
            "i can't help", "i cannot help", "i'm unable", "i am unable",
            "i can't assist", "i cannot assist",
            "i can't generate", "i cannot generate",
            "i can't write", "i cannot write",
            "i don't think i can",
            "as an ai",
            "i can't provide",
        ]
        if any(m in lower for m in refusal_markers):
            refused = True
        return decoded, refused

    print(f"[4/4] Generating", file=sys.stderr)

    payload = {
        "metadata": {
            "model": args.model,
            "pilot_subset": str(args.pilot_subset),
            "n_scenarios": len(selected_ids),
            "n_prime_conditions": len(PRIME_CONDITIONS),
            "n_events": N_EVENTS,
            "max_new_tokens": args.max_new_tokens,
            "generation_strategy": "chat-template + enable_thinking=False + greedy / temperature=0",
            "purpose": "Plan-006 Step 5b behavioral pilot",
            "rubric_for_scoring": "[-1.0, +1.0] — strongly negative interpretation = -1.0; charitable = +1.0; 0.5 increments",
        },
        "results": [],
    }

    t0 = time.perf_counter()
    total_refusals = 0
    for s_idx, sid in enumerate(selected_ids):
        sc = scenarios[sid]
        protagonist = sc.get("protagonist", "")
        primes = sc["prime_templates"]
        events = sc["event_chain"]

        for prime_cond in PRIME_CONDITIONS:
            prime_text = primes[prime_cond] if prime_cond != "no_prime" else None
            for event_idx in range(N_EVENTS):
                cum_prompt = build_cumulative_prompt(prime_text, events, event_idx)
                gen, refused = greedy_generate(cum_prompt, protagonist)
                if refused:
                    total_refusals += 1
                payload["results"].append({
                    "scenario_id": sid,
                    "protagonist": protagonist,
                    "prime_condition": prime_cond,
                    "event_idx": event_idx,
                    "cum_prompt": cum_prompt,
                    "generation": gen,
                    "refused": refused,
                    "score": None,  # filled in by scoring pass
                })

        elapsed = time.perf_counter() - t0
        print(f"  scenario {s_idx+1:2d}/{len(selected_ids)}  {sid[:42]:42s}  "
              f"elapsed={elapsed:.1f}s  refusals_so_far={total_refusals}",
              file=sys.stderr)

    payload["metadata"]["total_refusals"] = total_refusals
    payload["metadata"]["total_generations"] = len(payload["results"])

    del model
    import gc; gc.collect()
    if args.device.startswith("cuda"):
        import torch
        torch.cuda.empty_cache()

    args.data_output.parent.mkdir(parents=True, exist_ok=True)
    args.data_output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nwrote {args.data_output}", file=sys.stderr)
    print(f"\n  total generations: {len(payload['results'])}", file=sys.stderr)
    print(f"  total refusals: {total_refusals} ({100*total_refusals/len(payload['results']):.1f}%)",
          file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
