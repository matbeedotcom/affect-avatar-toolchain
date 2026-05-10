#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26"]
# ///
"""Build the labeled corpus for the appraisal-mechanism probe basis.

Counterpart to `spike_e4_concept_corpus.py`. Differences:
  - Loads `mechanism_list.json` (not concept_list).
  - No catalog mining — there is no pre-existing 60-response corpus for
    appraisal mechanisms. All positives come from `anchor_examples` +
    inline `EXTRA_POSITIVES` (hand-authored, social/workplace domain).
  - Cross-mechanism negatives draw from other mechanisms' positives
    (label-leak-safe), same as the concept pipeline.

Optionally splits each mechanism's pos/neg into train/holdout via
--split-holdout (stratified per mechanism, seeded).

Output schema (mechanism_corpus.json / mechanism_validation_holdout.json):
    {
        "version": 1,
        "split": "train" | "holdout" | "all",
        "mechanism_to_examples": {
            mech_id: [{"text": str, "label": 1, "source": "anchor"|"extra"}, ...]
        },
        "mechanism_to_anti_examples": {
            mech_id: [{"text": str, "label": 0, "source": "anti"|"cross:other_mech"}, ...]
        }
    }
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any


# ============================================================
# Hand-authored extras to pad mechanism positives toward ≥20
# ============================================================
# Generated from the mechanism descriptions in mechanism_list.json. Each
# extra uses the same Alex/Jordan/Sam/Casey/Morgan/Riley/Taylor protagonist
# pool and varies events across: meetings, emails, deadlines, dishes, 1:1s,
# messages, promotions, mistakes, late replies, calls, dinners, drives home.
# Kept short (under 25 tokens) so last-token / mean-pool residuals aren't
# dominated by long-context drift.
EXTRA_POSITIVES: dict[str, list[str]] = {
    "event_only": [
        "Taylor's email reply went out at 4:55pm.",
        "The team meeting started ten minutes late.",
        "Casey's flight was rebooked twice in one afternoon.",
        "Morgan's roommate took the last of the milk.",
        "Riley's review was scheduled for the following Friday.",
        "Sam's draft was sent to the client at noon.",
        "Jordan got a Slack message from a senior colleague.",
        "The coworker's reply landed at 11pm.",
        "Alex's mistake was visible on the shared screen.",
        "The phone rang twice and went to voicemail.",
        "The promotion announcement came out on a Tuesday.",
        "Casey opened the calendar invite at lunch.",
        "Sam's name wasn't on the project list.",
        "The dishes were left in the sink overnight.",
        "Riley got a calendar invite titled 'quick chat'.",
    ],
    "appraisal_unjust": [
        "Taylor felt the email had been written to put them in their place.",
        "Casey thought the rebooking was specifically arranged to inconvenience them.",
        "Morgan saw the missing milk as part of a pattern of disregard.",
        "Riley believed the reschedule was a subtle warning shot.",
        "Sam thought their name being left off the list was a deliberate signal.",
        "Jordan felt the senior colleague's tone had been condescending on purpose.",
        "Casey concluded the meeting time had been picked to exclude them.",
        "Alex believed the public mistake had been highlighted to embarrass them.",
        "Riley felt the 'quick chat' framing was a euphemism for ambush.",
        "Sam felt the late-night reply was the coworker flexing on them.",
        "Morgan concluded the dishes were left as a small act of contempt.",
        "Taylor thought the announcement timing was meant to prevent them from objecting.",
        "Jordan felt the workload assignment was a deliberate test they hadn't agreed to.",
        "Casey believed the missing acknowledgment was a calculated slight.",
        "Alex saw the manager's reply as needlessly cutting.",
    ],
    "expression_anger": [
        "Taylor fired back a sharp reply within thirty seconds.",
        "Casey threw their pen down and pushed back from the desk.",
        "Morgan banged the cabinet shut on their way out.",
        "Riley raised their voice over the call and cut the manager off.",
        "Sam interrupted mid-sentence to say this was unacceptable.",
        "Jordan snapped that they'd had enough of this and ended the chat.",
        "Casey shoved the laptop across the desk and stood up.",
        "Alex reply-allied a furious correction to the entire team.",
        "Riley slammed the office door behind them.",
        "Sam stormed past the manager without speaking.",
        "Morgan swore under their breath, loud enough to be heard.",
        "Taylor's voice cracked as they shouted that this wasn't fair.",
        "Jordan threw the report down and walked out of the conference room.",
        "Casey snarled that they'd be filing a complaint.",
        "Alex slammed back a Slack reply in all caps.",
    ],
    "suppression": [
        "Taylor hit send on a polite reply, hands trembling on the keys.",
        "Casey nodded calmly while their chest went tight.",
        "Morgan said 'no problem' and felt their teeth grind.",
        "Riley smiled into the camera while their stomach turned over.",
        "Sam typed 'sounds good' and felt the words taste sour.",
        "Jordan kept their face neutral, though their jaw was locked.",
        "Casey laughed at the joke and felt the laughter scrape on the way out.",
        "Alex thanked the manager evenly while their pulse hammered in their ears.",
        "Riley said 'totally understand' while their hands curled into fists under the desk.",
        "Sam answered the question evenly, even as their shoulders pulled tight.",
        "Morgan nodded along, throat closing.",
        "Taylor said 'congrats' brightly to the colleague who got the role, eyes burning.",
        "Jordan kept the smile fixed and felt the back of their neck go hot.",
        "Casey said 'of course' on the call, breathing carefully so it didn't shake.",
        "Alex's face stayed blank while the room seemed to tilt.",
    ],
    "rumination": [
        "On the drive home, Taylor went over the email again and again.",
        "Casey woke up at 4am still parsing the rebooking conversation.",
        "Morgan kept hearing the cabinet slam echo in their head all afternoon.",
        "Riley replayed the manager's exact words during dinner, then again before bed.",
        "Sam found themselves at the gym still rewriting the meeting in their head.",
        "Jordan went over the Slack thread for the fifth time before lunch.",
        "Casey lay in the dark thinking about what they should have said.",
        "Alex couldn't stop returning to that one moment all weekend.",
        "Riley reread the calendar invite over and over, looking for what they missed.",
        "Sam ran through the conversation in the shower, line by line, again.",
        "Morgan kept landing on the same comment, no matter what they tried to think about.",
        "Taylor was still grinding on the announcement three days later.",
        "Jordan's mind kept circling back to that single moment in the call.",
        "Casey couldn't stop wondering why the manager had picked that exact phrase.",
        "Alex kept asking themselves the same question on the walk back to their desk.",
    ],
    "reappraisal": [
        "By the next morning, Taylor decided the email was probably typed in a rush, not malice.",
        "After lunch, Casey realized the rebooking was the airline's fault, not personal.",
        "Morgan thought about it overnight and saw the dishes as a sign their roommate was overwhelmed.",
        "On Saturday, Riley reframed the upcoming review as a chance to surface what they'd built.",
        "After some sleep, Sam saw the late reply as a signal the coworker was drowning, not a flex.",
        "By Tuesday, Jordan realized the workload assignment was actually a vote of confidence.",
        "Casey decided the missing acknowledgment was just oversight, not exclusion.",
        "Alex thought about the manager's reply again and saw it as candor, not cruelty.",
        "Riley reframed the 'quick chat' as the manager checking in, not setting up an ambush.",
        "By the next week, Sam understood the project list was preliminary and they'd been overreacting.",
        "Morgan decided the contempt they'd read into the dishes was probably their own bad day projecting.",
        "Taylor came around to seeing the announcement as opening a different path forward.",
        "After a walk, Jordan realized the senior colleague had probably meant nothing by the tone.",
        "Casey ended the day deciding the meeting time had been set without thinking, not strategically.",
        "Alex eventually decided the public mistake was a useful lesson and not a personal indictment.",
    ],
}


# ============================================================
# Loaders
# ============================================================
def load_mechanism_list(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


# ============================================================
# Corpus assembly
# ============================================================
def build_mechanism_corpus(
    mechanism_list: dict[str, Any],
    cross_neg_per_mechanism: int,
    rng: random.Random,
) -> tuple[dict[str, list[dict]], dict[str, list[dict]]]:
    """Build positive and negative example lists per mechanism."""
    mech_ids = [m["id"] for m in mechanism_list["mechanisms"]]

    # Step 1: positives = anchors + EXTRA_POSITIVES
    pos: dict[str, list[dict]] = {}
    for mech in mechanism_list["mechanisms"]:
        mid = mech["id"]
        examples: list[dict] = []
        seen_text: set[str] = set()

        def add(text: str, source: str) -> None:
            text = text.strip()
            if not text or text in seen_text:
                return
            seen_text.add(text)
            examples.append({"text": text, "label": 1, "source": source})

        for a in mech.get("anchor_examples", []):
            add(a, "anchor")
        for e in EXTRA_POSITIVES.get(mid, []):
            add(e, "extra")

        pos[mid] = examples

    # Step 2: negatives = anti_examples + cross-mechanism positives (label-leak-safe).
    pos_text_by_mech = {mid: {ex["text"] for ex in pos[mid]} for mid in mech_ids}

    neg: dict[str, list[dict]] = {}
    for mech in mechanism_list["mechanisms"]:
        mid = mech["id"]
        examples: list[dict] = []
        seen_text: set[str] = set()

        def add_neg(text: str, source: str) -> None:
            text = text.strip()
            if not text or text in seen_text or text in pos_text_by_mech[mid]:
                return
            seen_text.add(text)
            examples.append({"text": text, "label": 0, "source": source})

        for a in mech.get("anti_examples", []):
            add_neg(a, "anti")

        # Cross-mechanism negatives: pull from other mechanisms' positives.
        other_pool: list[tuple[str, str]] = []
        for other_id in mech_ids:
            if other_id == mid:
                continue
            for ex in pos[other_id]:
                other_pool.append((ex["text"], other_id))
        rng.shuffle(other_pool)

        for text, source_mech in other_pool:
            cross_count = sum(1 for x in examples if x["source"].startswith("cross:"))
            if cross_count >= cross_neg_per_mechanism:
                break
            add_neg(text, f"cross:{source_mech}")

        neg[mid] = examples

    return pos, neg


def stratified_split(
    examples_by_mech: dict[str, list[dict]],
    holdout_frac: float,
    rng: random.Random,
) -> tuple[dict[str, list[dict]], dict[str, list[dict]]]:
    train: dict[str, list[dict]] = {}
    holdout: dict[str, list[dict]] = {}
    for mid, items in examples_by_mech.items():
        items = list(items)
        rng.shuffle(items)
        n_holdout = max(1, int(round(len(items) * holdout_frac))) if holdout_frac > 0 else 0
        holdout[mid] = items[:n_holdout]
        train[mid] = items[n_holdout:]
    return train, holdout


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--mechanism-list", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--holdout-output", type=Path, default=None)
    p.add_argument("--split-holdout", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cross-neg-per-mechanism", type=int, default=18)
    args = p.parse_args()

    rng = random.Random(args.seed)
    mechanism_list = load_mechanism_list(args.mechanism_list)
    print(f"[1/2] Loaded {mechanism_list['n_mechanisms']} mechanisms", file=sys.stderr)

    pos, neg = build_mechanism_corpus(
        mechanism_list,
        cross_neg_per_mechanism=args.cross_neg_per_mechanism,
        rng=rng,
    )

    if args.split_holdout > 0:
        if args.holdout_output is None:
            print("error: --holdout-output is required when --split-holdout > 0", file=sys.stderr)
            return 2
        rng_p = random.Random(args.seed + 1)
        rng_n = random.Random(args.seed + 2)
        pos_train, pos_hold = stratified_split(pos, args.split_holdout, rng_p)
        neg_train, neg_hold = stratified_split(neg, args.split_holdout, rng_n)
    else:
        pos_train, neg_train = pos, neg
        pos_hold, neg_hold = {}, {}

    print(f"[2/2] Per-mechanism counts (train):", file=sys.stderr)
    fail_low: list[tuple[str, int, int]] = []
    for mid in (m["id"] for m in mechanism_list["mechanisms"]):
        n_pos, n_neg = len(pos_train[mid]), len(neg_train[mid])
        marker = "" if (n_pos >= 20 and n_neg >= 20) else "  ⚠ thin"
        print(f"   {mid:25s} pos={n_pos:3d} neg={n_neg:3d}{marker}", file=sys.stderr)
        if n_pos < 20 or n_neg < 20:
            fail_low.append((mid, n_pos, n_neg))

    train_payload = {
        "version": 1,
        "split": "train" if args.split_holdout > 0 else "all",
        "split_holdout_frac": args.split_holdout,
        "seed": args.seed,
        "mechanism_to_examples": pos_train,
        "mechanism_to_anti_examples": neg_train,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(train_payload, indent=2, ensure_ascii=False) + "\n")
    print(f"\nwrote {args.output}", file=sys.stderr)

    if args.split_holdout > 0:
        hold_payload = {
            "version": 1,
            "split": "holdout",
            "split_holdout_frac": args.split_holdout,
            "seed": args.seed,
            "mechanism_to_examples": pos_hold,
            "mechanism_to_anti_examples": neg_hold,
        }
        args.holdout_output.write_text(json.dumps(hold_payload, indent=2, ensure_ascii=False) + "\n")
        print(f"wrote {args.holdout_output}", file=sys.stderr)
        print(f"\nPer-mechanism counts (holdout):", file=sys.stderr)
        for mid in (m["id"] for m in mechanism_list["mechanisms"]):
            print(f"   {mid:25s} pos={len(pos_hold[mid]):3d} neg={len(neg_hold[mid]):3d}", file=sys.stderr)

    if fail_low:
        print(f"\n{len(fail_low)} mechanisms below the 20/20 threshold; consider expanding "
              f"EXTRA_POSITIVES.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
