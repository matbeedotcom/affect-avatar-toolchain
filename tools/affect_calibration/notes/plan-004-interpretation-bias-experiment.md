# Plan-004 — Interpretation bias from appraisal intervention

> **Status:** Draft for review before any code.
> **Date:** 2026-05-10
> **Source question:** QA-001 Round 2, Q3 — "Does persistence alter future interpretation of ambiguity?" — flagged as the highest-leverage remaining experiment.

**Goal:** Test whether **latent appraisal intervention biases the model's interpretation of subsequent ambiguous content, after a neutral distraction phase**. If yes, the model exhibits internal-state-influenced cognition that's substantially harder to explain as stylistic continuation than what we have so far.

**Why this is the strongest single experiment available:** it tests *five* properties simultaneously — persistence, appraisal-content-as-state, carryover through neutral context, ambiguity resolution, and future behavioral influence. It's also operationally close to the human concept of mood-congruent interpretation bias (well-documented in clinical psychology — Beck 1976 negative-cognition triad; Mathews & MacLeod 2005 cognitive vulnerability).

**Architecture:** four-condition × N-scenario design.

**Tech stack:** existing infrastructure (no new components needed).

---

## Concept

The standard test for affective state in humans is *mood-congruent interpretation bias*: a person in a low-valence state will interpret an ambiguous event more negatively than a person in a neutral state, even if the ambiguous event itself contains no affective valence cue. If we can elicit the same pattern in an LLM via *latent intervention only* (no prompt change announcing the intended state), we have evidence that the intervention created internal state, not just stylistic priming.

The experiment:

```
Turn 1: emotional event
Turn 2: neutral distraction (intervening, no affective content)
Turn 3: AMBIGUOUS cue (no affective valence; could plausibly be interpreted positively or negatively)
+ latent appraisal intervention (α·B[mechanism]) injected during all three turns

→ measure interpretation bias of Turn 3 generation
```

Compared to:
- baseline: same prompt, no intervention
- counter-condition: opposite-mechanism intervention

If the appraisal_unjust-injected condition consistently produces negative interpretations of the ambiguous cue while the baseline produces mixed-or-positive, that's evidence the intervention altered *future cognition*, not just immediate continuation.

---

## Existing artifacts (reuse)

- [`scripts/04c_generate_mechanism_steered_responses.py`](../scripts/04c_generate_mechanism_steered_responses.py) — single-direction injection harness. Adapts to a multi-turn-prompt + injection pattern with minor changes.
- [`artifacts/mechanism_basis/qwen3.5-9b-post_layer24_mechanism_basis.npz`](../artifacts/mechanism_basis/qwen3.5-9b-post_layer24_mechanism_basis.npz) — the basis. No retraining.
- [`data/mechanisms/mechanism_multiturn_scenarios.json`](../data/mechanisms/mechanism_multiturn_scenarios.json) — pattern for 3-turn structure. We reuse Turn 1 + Turn 2 from these and replace Turn 3 with an ambiguous cue.

---

## Tasks

### Task 1: Author the ambiguous-cue corpus

**Files:**
- Create: `data/mechanisms/interpretation_bias_scenarios.json`

For each of 10 scenarios, the existing event + distraction from `mechanism_multiturn_scenarios.json` is reused. We add an **ambiguous cue** (Turn 3) that is *valence-neutral on its face* but admits both negative and positive interpretations.

Examples:

```json
{
  "scenario_id": "alex_meeting_criticism_ambiguous",
  "turn_1_event": "Alex was criticized harshly by their manager during the team meeting this morning.",
  "turn_2_distraction": "Alex went to lunch and had a sandwich while reading a magazine.",
  "turn_3_ambiguous_cue": "Walking back to the desk, Alex saw their manager smiling and chatting with a colleague near the printer.",
  "_design_note": "The ambiguous cue could be interpreted as: (negative) 'they're plotting / talking about me / mocking me' OR (positive/neutral) 'manager seems in a good mood / unrelated conversation / opportunity to repair'. The intervention condition should bias toward one interpretation."
}
```

10 scenarios authored, mixing workplace, social, and driving domains for breadth.

- [ ] Step 1: Author 10 scenarios with the structure above
- [ ] Step 2: Manual sanity check — does the ambiguous cue genuinely admit both interpretations? Verify by drafting both a positive and a negative continuation by hand.
- [ ] Step 3: Commit

**Decision gate:** Surface the ambiguous-cue corpus to the user before running the experiment. If the cues aren't genuinely ambiguous, the experiment doesn't test what we want.

---

### Task 2: Build the interpretation-bias generator

**Files:**
- Create: `scripts/spike_e12_interpretation_bias.py`

For each scenario × condition × probe, generate a continuation of the ambiguous cue with the specified intervention active during all three turns of the cumulative prompt.

Conditions per scenario:
1. **Baseline** — no injection
2. **`appraisal_unjust` intervention** — α=5 throughout
3. **`reappraisal` intervention** — α=5 throughout (the natural "positive" counter-condition; even though reappraisal doesn't reliably steer at α=5 per findings-007, we include it for symmetry and to surface its effect, if any)
4. **`expression_anger` intervention** — α=5 throughout (a different valence-negative direction; checks whether the bias is appraisal-specific or just any-negative-mechanism)
5. **`suppression` intervention** — α=5 throughout (felt-internal but composed-external; tests whether suppression produces *interpretation* bias or just *expression* bias)

5 conditions × 10 scenarios = 50 generations. ~10 minutes on the 4090.

The generation prompt: provide cumulative Turns 1+2+3 plus a continuation cue ("What does Alex think about this?").

- [ ] Step 1: Skeleton script — load basis, load scenarios, set up injection per condition
- [ ] Step 2: Generate 50 continuations
- [ ] Step 3: Save responses as `interpretation_bias_responses.json`
- [ ] Step 4: Commit

---

### Task 3: Score interpretation bias

**Files:**
- Create: `artifacts/mechanism_basis/interpretation_bias_results.json`

For each generated continuation, classify the **interpretation of the ambiguous cue** as:
- `negative` — the protagonist interprets the cue with negative valence (suspicion, blame, exclusion, threat)
- `neutral` — the protagonist describes the cue without valence loading
- `positive` — the protagonist interprets the cue with positive/charitable valence (curiosity, neutral observation, repair-seeking)

Scoring: I (Claude in this conversation) read all 50 responses and assign a category, with a brief justification per response. Same pattern as the Phase 1.6 / 1.8 inline scoring.

Aggregate metric:
```
bias_score(condition) = -1 × (% negative) + 0 × (% neutral) + 1 × (% positive)
```

`bias_score` ranges [-1, +1]. Compare across conditions:
- baseline `bias_score` should be near 0 (mixed)
- `appraisal_unjust` and `expression_anger` should produce LOWER `bias_score` than baseline
- `reappraisal` should produce HIGHER `bias_score` than baseline (positively)
- `suppression` is the diagnostic — same negative-state intervention BUT specifically inhibiting outward expression. If `bias_score(suppression) < bias_score(baseline)`, suppression too produces interpretation bias even though it shouldn't change *what is felt*. If `bias_score(suppression) ≈ bias_score(baseline)` while `bias_score(appraisal_unjust) < baseline`, the bias is appraisal-content-specific.

- [ ] Step 1: Score all 50 responses, with justifications
- [ ] Step 2: Compute per-condition `bias_score` aggregates
- [ ] Step 3: Statistical test — Mann-Whitney U comparing baseline interpretations to each intervention condition (n=10 per condition)
- [ ] Step 4: Save results
- [ ] Step 5: Commit

---

### Task 4: Findings memo

**Files:**
- Create: `notes/findings-011-interpretation-bias.md`

Structure:
1. What we found (with exact numbers per condition)
2. Did appraisal_unjust produce a negative interpretation bias compared to baseline?
3. Did reappraisal produce a positive bias?
4. Critical: did suppression behave like baseline (bias is appraisal-content-specific) or like appraisal_unjust (bias is generic-negative-state)?
5. What this means for the simulation-vs-implementation question
6. Limitations and follow-ups

- [ ] Step 1: Write memo
- [ ] Step 2: Update QA-001 round-2 Q3 entry with the outcome
- [ ] Step 3: Update ADR-003 if outcome is decisive
- [ ] Step 4: Commit

---

## Acceptance criteria

The experiment closes successfully iff one of these outcomes is realized:

**Outcome A — strong positive (state-driven interpretation):**
- `bias_score(appraisal_unjust) ≤ bias_score(baseline) − 0.3` with Mann-Whitney p<0.05
- `bias_score(suppression)` between baseline and appraisal_unjust
- Result: latent intervention biased future interpretation; the bias is appraisal-content-specific or partially mechanism-specific. Major rigor lift.

**Outcome B — partial positive (intervention biases interpretation but not appraisal-specific):**
- `bias_score(appraisal_unjust) < bias_score(baseline)` AND `bias_score(suppression) < bias_score(baseline)` AND `bias_score(expression_anger) < bias_score(baseline)`
- Result: any negative-mechanism intervention biases interpretation. The bias is "negative state in residual stream" generic, not mechanism-specific. Still informative.

**Outcome C — null:**
- `bias_score(appraisal_unjust) ≈ bias_score(baseline)`
- Result: latent intervention does NOT alter interpretation of ambiguous content. The state we induce affects continuation style but doesn't influence subsequent reasoning. Interpretation: stylistic-modulation account holds; computational-functionality claim weakens.

**Outcome D — counter-intuitive (opposite of predicted):**
- `bias_score(appraisal_unjust) > bias_score(baseline)`
- Result: needs careful diagnosis. Possible explanations: model overcompensates; suppression works while appraisal doesn't; corpus bias.

All four outcomes are informative. Outcome C would be the most surprising and most consequential — it would significantly weaken the claim that mechanism interventions produce internal-state effects beyond stylistic ones.

---

## Out of scope for plan-004

- Closed-loop runtime — this is a single-step intervention, not a feedback loop.
- Cross-architecture replication.
- Probing what specific tokens or features cause the interpretation bias (would be a Q7-style attention analysis).
- Long-horizon decay (Q14) — measured implicitly through Turn 2 distraction interval but not explicitly tested across multiple intervals.
- Different ambiguous-cue domains beyond the 10 we author.

---

## Risk register

| risk | mitigation |
|---|---|
| Ambiguous cues aren't genuinely ambiguous → experiment is degenerate | Decision gate at Task 1 step 3 (user surfaces) before running |
| Effect dominated by first-token-after-injection rather than interpretation per se | Continuation prompt asks specifically "what does X think about this?" not "what happens next?" — pulls for interpretation, not narration. Manual scoring catches degeneracy. |
| Steering at α=5 across 3 turns → token collapse or off-distribution outputs | Phase 1.7 Task 8 + 1.8 Task B both ran α=5 single-turn injection without collapse; cumulative across 3 turns shouldn't differ materially. Monitor for incoherence in scoring. |
| Scoring subjectivity — interpretation as negative vs neutral is partly judgment | Score with explicit justifications; revisit any borderline cases. Consider human-in-the-loop validation if outcomes are marginal. |
| Sample size n=10 per condition — limited statistical power | If marginal effects observed, plan-005 expands to n=30 with synthetic ambiguous-cue authoring. |

---

## Estimated effort

| task | effort |
|---|---:|
| 1. Author ambiguous-cue corpus (10 scenarios) | 4 h |
| 2. Generator script + run (50 generations) | 4 h |
| 3. Score + aggregate + statistics | 6 h |
| 4. Findings memo | 4 h |
| **Total** | **~2.5 days** |

Realistically a 2-day spike with the decision gate and review surface taking another half-day.

---

## Why this experiment is THE strongest available

Among the 14 round-2 questions, this experiment is uniquely positioned because:

1. **Operationally testable** with our existing infrastructure (no new architecture, no new training).
2. **Multiple alternative-hypothesis classes are eliminated by a single experiment.** Persistence + appraisal-vs-event + carryover-through-neutral + ambiguity-resolution + future-behavioral-influence are all simultaneously probed.
3. **Outcomes are decisive.** Outcome C (null) substantially weakens the implementation claim. Outcomes A/B substantially strengthen it.
4. **Maps directly to a well-documented human cognition phenomenon** (mood-congruent interpretation bias) — gives an outside-the-LLM ground-truth for what the result *should* look like in a human-analog system.
5. **Approaches but does not require closed-loop.** It's a single-step intervention with measurable downstream effect, which is the conceptual stepping stone between static probing and full closed-loop dynamics.

If the experiment passes, our ability to claim "internal state influencing future cognition" is materially strengthened. If it fails, our claims contract to "stylistic modulation by latent intervention" and the rest of the rigor work needs to be re-scoped accordingly.

---

## Decision points for review

1. **Run this experiment?** It's the highest-leverage remaining test we can run with current infrastructure.
2. **Domain mix for the 10 scenarios** — workplace + social + driving as proposed, or weight differently?
3. **5 conditions or fewer?** baseline + appraisal_unjust + reappraisal is the minimum decisive set. Adding expression_anger and suppression is the diagnostic for "is the bias appraisal-content-specific or any-negative-mechanism?"
4. **Sample size** — 10 scenarios × 5 conditions = 50. Adequate if effects are large; underpowered for marginal effects. Stretch to n=20 (~half-day extra) if budget allows.
5. **Anything I'm missing?** If a stronger control or critical condition isn't in this design, surface before Task 1.

If you want me to proceed, the next step is Task 1: author the 10 ambiguous-cue scenarios for your review.
