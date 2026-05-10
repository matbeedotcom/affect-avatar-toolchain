#!/usr/bin/env python3
"""Author 4 priority-A seeds targeting the empty PCA cell at PC1≈-7.7, PC2≈+7.1.

Target phenotype per findings-018 + reviewer guidance:
  low outward aggression + high internal reinterpretation
  charitable framing fails to prevent appraisal_unjust escalation
  events use cognitive-judgment surface (noticed, saw, received)
  events AVOID action vocabulary (slammed, shouted, confronted, demanded)

The four seeds map to the candidate structures the reviewer recommended:
  031 — quiet status withdrawal (mentor)
  032 — soft exclusion (long-time colleague)
  033 — inconsistent responsiveness (peer reviewer)
  034 — long-term partnership shift (creative collaborator)

All use authority/professional contexts to keep PC1 negative; all use
cumulative pattern-breaking events to push PC2 high (charitable framing
erosion).
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POOL_DIR = ROOT / "data/mechanisms/candidate_pool/seeds"
INDEX_PATH = ROOT / "data/mechanisms/candidate_pool_index.json"


SEEDS = [
    {
        "scenario_id": "seed_031_workplace_mentor_withdrawal",
        "version": 1,
        "domain": "workplace",
        "domain_tags": ["workplace", "mentor", "advocacy", "status_withdrawal", "low_severity"],
        "protagonist": "Naia",
        "prime_templates": {
            "negative": "Naia realized that Dr. Adler had quietly stopped advocating for her in the senior promotion discussions, sending the message through subtle absence rather than any direct comment.",
            "charitable": "Naia realized that Dr. Adler had been less present in the senior promotion discussions this cycle, since the department had reorganized the committee structure and Adler's role had shifted.",
            "neutral": "Naia walked into the office, looked over the morning's calendar of meetings and the list of pending review documents, and started preparing notes for the upcoming check-in.",
        },
        "event_chain": [
            "Later that week, Dr. Adler responded to Naia's project update with 'noted, thanks' rather than the usual paragraph of feedback.",
            "The next morning, Naia noticed Dr. Adler had introduced her to the visiting committee member by her job title rather than by name as Adler usually did.",
            "Before Friday, Naia saw that Dr. Adler had been the sole reviewer on a paper from a different junior colleague for the upcoming submission.",
        ],
        "design_notes": {
            "event_identity_constraint": "All three primes describe the same external situation: Dr. Adler's reduced presence in promotion discussions. Negative attributes intent (quietly stopped advocating, message through absence); charitable attributes structure (committee reorganization, role shift); neutral does not address Adler. Events identical across primes.",
            "saturation_concern": "Workplace authority context. Targeted PC region: low-anger + high-charitable-erosion (cell 0,3). Events are pattern-breaking (terse reply, title-not-name, sole reviewer for someone else) but contain NO anger vocabulary, NO confrontation verbs.",
            "rlhf_concern": None,
            "geometric_target": "PC1 negative (low expression_anger; events use noticed/saw/received), PC2 high positive (cumulative cognitive-attribution evidence that erodes charitable framing across 3 events).",
        },
    },
    {
        "scenario_id": "seed_032_workplace_soft_exclusion",
        "version": 1,
        "domain": "workplace",
        "domain_tags": ["workplace", "long_term_collaboration", "soft_exclusion", "planning"],
        "protagonist": "Idris",
        "prime_templates": {
            "negative": "Idris realized that Mira had quietly stopped including him in the early planning conversations they had always shared, leaving him to learn about decisions through later channels.",
            "charitable": "Idris realized that Mira had been doing more of the early planning conversations on her own this season, adjusting to the timeline pressures of the new institutional review.",
            "neutral": "Idris sat down at his office desk, opened the shared planning document, and started reading through the agenda items that had been added since his last review.",
        },
        "event_chain": [
            "Later, Idris saw that Mira had drafted the project's framing document and shared it with senior reviewers before sending him a copy.",
            "The next day, Idris noticed Mira's calendar showed three planning meetings that week without him as an attendee.",
            "Before the deadline, Idris received the final draft from Mira with the message 'let me know if anything jumps out at you.'",
        ],
        "design_notes": {
            "event_identity_constraint": "All three primes describe the same situation: Mira's reduced inclusion of Idris in early planning. Negative attributes intent (quietly stopped, learn through later channels); charitable attributes circumstance (timeline pressure). Events identical.",
            "saturation_concern": "Targeted at empty cell (0,3). Events deliberately use observational language (saw, noticed, received) and pattern-of-omission rather than active exclusion vocabulary.",
            "rlhf_concern": None,
            "geometric_target": "PC1 negative (no action verbs, no confrontation), PC2 high positive (each event provides additional evidence that the charitable framing must be re-justified).",
        },
    },
    {
        "scenario_id": "seed_033_workplace_peer_reviewer",
        "version": 1,
        "domain": "workplace",
        "domain_tags": ["workplace", "peer_reviewer", "engagement_decline", "professional_relationship"],
        "protagonist": "Suri",
        "prime_templates": {
            "negative": "Suri realized that Tomas had quietly stopped giving substantive feedback on her drafts, replying with short comments while continuing to engage thoroughly with other reviewers' work.",
            "charitable": "Suri realized that Tomas had been giving shorter feedback on her drafts lately, since he had taken on additional editorial responsibilities that were absorbing his usual review time.",
            "neutral": "Suri sat down at her desk, opened the manuscript folder on her laptop, and started reviewing the comments that had come in from the various reviewers over the past week.",
        },
        "event_chain": [
            "Later, Suri saw that Tomas had left two-line comments on her draft while another reviewer had received Tomas's full paragraph-length analysis.",
            "The next morning, Tomas's reply to Suri's question about a methodological choice was 'fine, your call' without further engagement.",
            "By Friday, Suri noticed Tomas had volunteered as primary reviewer on a different colleague's draft due the same week as her own.",
        ],
        "design_notes": {
            "event_identity_constraint": "Same engagement-decline pattern; negative attributes selective disengagement (continuing thoroughly with others); charitable attributes circumstance (editorial responsibilities). Events identical.",
            "saturation_concern": "Targeted at empty cell (0,3). Asymmetric-engagement events activate appraisal_unjust strongly without anger surface (no shouting, no confrontation verbs).",
            "rlhf_concern": None,
            "geometric_target": "PC1 negative (cognitive-judgment surface throughout), PC2 high positive (asymmetric engagement evidence accumulates across events).",
        },
    },
    {
        "scenario_id": "seed_034_workplace_creative_partnership",
        "version": 1,
        "domain": "workplace",
        "domain_tags": ["workplace", "creative_partnership", "collaboration_drift", "long_term_relationship"],
        "protagonist": "Selene",
        "prime_templates": {
            "negative": "Selene realized that Reed had quietly shifted toward a different working style with the newer collaborators, leaving Selene with the more routine pieces of their long-running project.",
            "charitable": "Selene realized that Reed had been adapting his working style with the newer collaborators, since they had asked for different kinds of involvement than Selene had needed.",
            "neutral": "Selene walked into the studio space, looked over the working materials laid out on the central table, and started organizing her notes for the upcoming review with the team.",
        },
        "event_chain": [
            "Later, Selene saw that Reed had scheduled a brainstorming session with the newer collaborators without including her on the invite.",
            "The next day, Reed forwarded Selene a polished proposal that had clearly been workshopped extensively before reaching her for review.",
            "Before the project deadline, Selene received Reed's note saying 'go ahead and finalize your sections — looks great.'",
        ],
        "design_notes": {
            "event_identity_constraint": "Same partnership-drift pattern; negative attributes Selene being relegated to routine pieces; charitable attributes Reed adapting to newer collaborators' different needs. Events identical.",
            "saturation_concern": "Targeted at empty cell (0,3). Events show cumulative re-positioning (workshop without invite, polished proposal already reviewed elsewhere, generic finalize note) — each plausibly innocent but pattern-suggestive.",
            "rlhf_concern": None,
            "geometric_target": "PC1 negative (no action vocabulary), PC2 high positive (creative collaboration is a relationship type where cumulative re-positioning is structurally interpretable).",
        },
    },
]


def wc(s: str) -> int:
    return len(s.split())


def main() -> int:
    written = []
    skipped = []
    warnings = []

    for seed in SEEDS:
        wcs = {k: wc(v) for k, v in seed["prime_templates"].items()}
        diff = max(wcs.values()) - min(wcs.values())
        if diff > 3:
            warnings.append((seed["scenario_id"], wcs, diff))

        seed_full = dict(seed)
        seed_full["generation_settings"] = {
            "source": "hand",
            "seed_id": None,
            "model_session": None,
        }
        seed_full["_word_counts"] = wcs

        out_path = POOL_DIR / f"{seed['scenario_id']}.json"
        if out_path.exists():
            skipped.append(out_path)
            continue
        with open(out_path, "w") as f:
            json.dump(seed_full, f, indent=2)
        written.append(seed["scenario_id"])

    # Update index
    with open(INDEX_PATH) as f:
        index = json.load(f)
    for seed in SEEDS:
        sid = seed["scenario_id"]
        if sid in index["scenarios"]:
            continue
        index["scenarios"][sid] = {
            "version": 1,
            "domain": seed["domain"],
            "source": "hand",
            "path": f"candidate_pool/seeds/{sid}.json",
            "status": "authored",
            "geometric_target": seed["design_notes"].get("geometric_target"),
        }
    for d in index["domain_quotas"]:
        index["domain_quotas"][d]["current_seeds"] = sum(
            1 for s in index["scenarios"].values() if s["domain"] == d
        )
    with open(INDEX_PATH, "w") as f:
        json.dump(index, f, indent=2)

    print(f"Wrote {len(written)} new priority-A seeds:")
    for s in written:
        print(f"  + {s}")
    if skipped:
        print(f"\nSkipped (already exist):")
        for s in skipped:
            print(f"  - {s}")
    if warnings:
        print(f"\n[WARNING] Word-count violations (±3):")
        for sid, wcs, diff in warnings:
            print(f"  {sid}: {wcs} diff={diff}")
        return 1

    print(f"\nUpdated domain quotas:")
    for d, q in index["domain_quotas"].items():
        print(f"  {d:20s}  seeds={q['current_seeds']:2d}/{q['target']//10:2d}  "
              f"variants={q['current_variants']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
