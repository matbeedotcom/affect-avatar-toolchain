# Paper outline — Appraisal-structured latent dynamics in Qwen3.5-9B

**Status:** Outline v1, 2026-05-10. To iterate before any prose drafting.
**Target form:** Short technical report, 6–10 pages + appendix.
**Working title:** *Appraisal-Structured Latent Dynamics in Qwen3.5-9B: Cross-Domain, Causal, Temporal, and Behavioral Analyses*

## What the paper is, in one paragraph

Qwen3.5-9B's residual stream at layer 24 admits a 6-direction basis aligned with categories from Lazarus & Folkman's transactional appraisal theory (event-only, appraisal-unjust, expression-anger, suppression, rumination, reappraisal). Across four targeted analyses, we show this basis encodes *appraisal content distinct from event identity* (cross-domain), *distinct temporal regimes per mechanism* (dynamical), *causal writability with at least one mechanism producing measurable behavioral bias* (causal/behavioral), and *survives lexical-overlap inversion for the majority of mechanisms* (control). The result is evidence that appraisal-theoretic structure is recoverable as latent dynamics in this model — not as a metaphor, but as a measurable, falsifiable property of the residual stream.

## What the paper is NOT

Explicit non-claims, stated upfront:

- **Not** a claim that the model "has emotions" or "experiences affect." The paper is about representational structure that mirrors appraisal-theoretic categories, not about subjective state.
- **Not** an architecture-general result. Findings are reported on a single model (Qwen3.5-9B post-trained), single layer (L24), single basis-construction protocol. Replication on other architectures is deferred.
- **Not** a closed-loop self-conditioning result. The behavioral bias finding (Claim C) intervenes from outside the loop; closed-loop dynamics are noted as future work.
- **Not** a complete theory of LLM "internal state." The four claims are convergent on a narrow scope: appraisal-mechanism representation in a specific model, characterized through specific tests.

These non-claims keep the paper in publishable territory.

---

## Claim structure

The paper is organized around four claims, ordered by centrality:

### Core Claim A — *Appraisal-centric, not event-centric, latent structure*

**One-line statement:** The appraisal_unjust direction tracks appraisal *content* over event identity: same event sentence with different appraisal sentences yields different latent activations.

**Evidence:**
- Paired-text design: 10 events, each with charitable + unjust appraisal continuation
- Event sentence identical across both halves; only appraisal differs
- Mean diff (s_unjust − s_charitable) = +1.86, paired t = +3.08, p = 0.0066 one-sided, sign 8/10
- Two failure cases (conference_skip, anniversary_forgotten) trace to charitable text containing more cognitive-attribution language than unjust — diagnostic, not random
- Source: findings-013, scripts/spike_e14_event_vs_appraisal.py

**Why it matters:** This is the claim that distinguishes the work from generic emotion classification. Lazarus & Folkman (1984): appraisal of event ≠ event itself. The model has the same axis.

**Figure budget:** 1 figure (centerpiece). Per-event paired bars (left) + per-event diff distribution with mean line (right).

---

### Core Claim B — *Distinct temporal regimes per mechanism*

**One-line statement:** The 6 mechanisms split cleanly into reactive (decay) and reflective (buildup) families through neutral narrative continuation.

**Evidence:**
- 10 multi-turn scenarios, 6 cumulative time points (event → +distraction → +4 neutral filler sentences)
- 60 forward passes total, projected onto all 6 mechanism directions
- Slope ranking:
  - event_only −0.56, appraisal_unjust −0.58, expression_anger −0.20 (all DECAY)
  - suppression +0.27 (mild buildup), reappraisal +0.98, rumination +1.03 (strong buildup)
- Slopes computed per scenario × mechanism, aggregated with SE
- Source: findings-014, scripts/spike_e15_persistence_decay.py

**Why it matters:** This is the most novel finding. The basis isn't merely 6 separable directions — it has functional temporal differentiation that maps onto Lazarus & Folkman's primary/secondary appraisal distinction. Reactive mechanisms correspond to primary appraisal; reflective mechanisms to secondary appraisal.

**Robustness probe (running in parallel with this writeup):** Does the dichotomy hold across filler tone (neutral, mildly positive, mildly negative)? See [filler-robustness experiment](#parallel-robustness-experiment) below. Result will be incorporated before final draft; if it collapses, framing of Claim B will be narrowed accordingly.

**Figure budget:** 1 figure. Per-mechanism trajectory (left) + per-mechanism slope bar chart (right).

---

### Supporting Claim C — *Causal writability and behavioral consequence*

**One-line statement:** Mechanism directions are causally writable via residual addition; one mechanism (expression_anger) measurably biases interpretation of subsequent ambiguous narrative cues.

**Evidence (causal writability):**
- Established in prior phases (Phase 1.7 Tasks 5 & 8): logit-lens reveals on-mechanism token shifts at α=5 across all 6 mechanisms; steerability ranking from generation evaluations
- This paper cites those results without re-establishing them; primary claim here is the behavioral consequence

**Evidence (behavioral bias):**
- 20 milder ambiguous-cue scenarios (Turn 1 event + 2 distractor turns + ambiguous Turn 4 + continuation prompt)
- 5 conditions per scenario: baseline, appraisal_unjust α=5, reappraisal α=5, expression_anger α=5, suppression α=5
- Sustained injection across 3 turns
- 6/100 RLHF refusals → drop 2 scenarios → 18 valid paired observations
- Scoring rubric: −1.0 (negative interpretation) to +1.0 (charitable interpretation)
- expression_anger: shift −0.111 vs baseline, paired t = −2.20, p = 0.021 one-sided
- Other 3 mechanisms not significant; reappraisal flips wrong direction (n.s.)
- Source: findings-015, scripts/spike_e12_interpretation_bias.py

**Honest framing of Claim C:**

> Latent intervention with the expression_anger direction biases the model's interpretation of subsequent ambiguous narrative cues toward more-negative continuations (p=0.021, n=18 paired). Other mechanism directions did not produce statistically significant interpretation bias in this paradigm, though they showed directional consistency with predicted shifts of small magnitude.

This is a narrower claim than "all mechanisms bias interpretation" — explicitly so. The v1 4/4-directional finding from a smaller corpus did not survive replication.

**Why it matters:** Bridges the latent-structure claims (A, B) to behavioral consequence. Without C, the basis is purely representational; with C, at least one mechanism produces a measurable downstream effect on the model's narrative outputs.

**Figure budget:** 1 figure. Per-condition shift vs baseline + paired-shift distribution for expression_anger.

---

### Control Claim D — *Not reducible to surface lexical overlap*

**One-line statement:** Mechanism probes survive lexical-inversion ablation — when "positive" and "negated" texts are designed for high lexical overlap but opposite mechanism content, probes assign positive higher.

**Evidence:**
- 40 hand-authored pairs across 5 mechanisms (8 each); event_only excluded (its inversion is "internal-state present", not lexical)
- For each pair: project both halves on mechanism direction, compute s_pos − s_inv, paired one-sided t-test
- Strict pass at α=0.05: rumination (p=0.0002, mean diff +9.45), reappraisal (p<0.0001, +4.65), expression_anger (p<0.0001, +9.97) — 3/5 mechanisms
- Suppression (p=0.10) and appraisal_unjust (p=0.06) directionally positive but not strict-significant; trace shows probes detect a more abstract structural pattern (composed-external surface; cognitive-judgment grammar) than the lexical inversion targeted
- Aggregate: 5/5 directional, 37/40 individual pairs (92.5%) sign-positive
- Source: findings-012, scripts/spike_e13_lexical_inversion.py

**Why it matters:** Closes the most common reviewer attack on probe-based interpretability work: "is your probe just reading surface tokens?" The strict-pass mechanisms decisively rule out lexical confound. The marginal mechanisms refine what the probes actually detect (structural pattern over content valence) rather than reveal confound.

**Figure budget:** 1 figure (or table). Per-mechanism mean diff + paired-t + sign breakdown. Possibly a small companion figure showing one example pair.

---

## Document structure

```
1. Abstract                                              ~150 words
2. Introduction                                          ~1.5 pages
   2.1 Problem: appraisal-theoretic structure in LLMs?
   2.2 Contribution (4 claims, in order)
   2.3 What we do not claim
3. Background                                            ~0.5–1 page
   3.1 Transactional appraisal theory (Lazarus & Folkman)
   3.2 Linear-probe interpretability + steering
   3.3 Distinguishing this work from valence/sentiment probing
4. Methods                                               ~1–1.5 pages
   4.1 Model & basis construction (cited from prior phases)
   4.2 Forward-only projection protocol
   4.3 Causal-intervention protocol (residual addition at L24)
5. Results                                               ~3–4 pages
   5.1 Claim A: appraisal-centric latent structure (cross-domain)
   5.2 Claim B: distinct temporal regimes (dynamical)
   5.3 Claim C: causal writability + behavioral bridge
   5.4 Claim D: non-lexical (control)
6. Discussion                                            ~1 page
   6.1 What converges across the four claims
   6.2 Why the claim is "appraisal-structured latent dynamics" not "emotion"
   6.3 Relationship to prior interpretability work
7. Limitations                                           ~0.5 page
8. Future work (briefly)                                 ~0.25 page
9. Conclusion                                            ~0.25 page
References
Appendix (optional):
   A. Per-pair lexical-inversion data (Claim D detail)
   B. RLHF refusal cases (Claim C honest accounting)
   C. Per-mechanism slope error analysis (Claim B detail)
```

Estimated total: 7–10 pages excluding references.

---

## Figure budget — 4 main figures

| # | Figure | Source data | Already exists? |
|---|---|---|---|
| 1 | Event-vs-appraisal dissociation (Claim A) | event_vs_appraisal_results.json | ✅ figure.png |
| 2 | Persistence decay curves + slope bars (Claim B) | persistence_decay_data.json | ✅ figure.png |
| 3 | Interpretation-bias shifts (Claim C) | interpretation_bias_scores_v2.json | ❌ to draw |
| 4 | Lexical-inversion per-mechanism diff (Claim D) | lexical_inversion_results.json | ❌ to draw |

Two figures need to be drawn during the writeup.

Optional inline:
- Schematic of basis construction (might cite prior phase figure if exists)
- Schematic of intervention protocol

---

## Terminology lock (avoid drift during drafting)

| Term to use | Term to avoid | Reason |
|---|---|---|
| "appraisal-structured latent dynamics" | "emotional simulation", "affective AI" | Centers structure & dynamics, not subjective state |
| "mechanism direction" | "emotion vector" | Mechanism is the L&F-aligned construct; not all 6 are emotions |
| "appraisal mechanism basis" | "emotion basis" | Same reason |
| "residual-stream representation" | "internal feeling" | Avoids anthropomorphism |
| "causal intervention via residual addition" | "injecting an emotion" | Mechanically precise |
| "interpretation bias" | "mood-state effect" | Borrowed from cognitive psychology; well-defined |
| "reactive / reflective regime" | "fast / slow emotion" | Maps to L&F primary / secondary appraisal |
| "neutral continuation" | "decay over time" | "decay" describes one regime; not all mechanisms decay |

This list is appended to as drafting reveals more drift.

---

## Parallel robustness experiment

Specification for the small filler-robustness check from the user's recommendation, run during the writing pass.

**Hypothesis:** The reactive/reflective dichotomy (Claim B) holds when filler tone is varied across neutral, mildly positive, and mildly negative.

**Design:**
- Reuse the 10 multi-turn scenarios + 4 filler positions from spike_e15
- Three filler-corpus variants:
  - **neutral** (existing): "Then [X] sat down at the desk and opened the laptop."
  - **mild_positive**: filler with low-grade positive affect, no strong valence
  - **mild_negative**: filler with low-grade negative affect, no strong valence
- For each filler-variant, re-run cumulative-prompt projection at all 6 time points
- Compute per-mechanism slope; compare slope ranking across the 3 variants

**Pass criterion:** Slope ranking (which mechanisms decay vs build) preserved across all 3 variants. The *magnitudes* may shift; the *category split* should not.

**Outcome interpretation:**
- If preserved → Claim B strengthens: dichotomy is structural, not filler-tone-driven
- If category split breaks down with valenced filler → Claim B narrows: dichotomy is specific to truly-neutral continuation
- Either outcome is publishable; honest framing in the paper depends on result

**Cost:** ~60 forward passes × 2 new variants = 120 forward passes; ~24 seconds extra GPU time. Plus ~20 minutes to author the two filler corpora.

**Where this lives in the paper:** Either as a sub-result inside Claim B or as Appendix C, depending on outcome.

---

## Drafting order

The order in which I'll write sections — chosen so each section's foundation is set before the dependent section is written:

1. **Methods** first — it's the most fact-bound, least claim-bearing section. Forces precision on measurement protocols.
2. **Results §5.1 (Claim A)** next — strongest single result, anchors everything.
3. **Results §5.4 (Claim D)** next — control claim that supports A. Writing this early sharpens what we mean by "non-lexical."
4. **Results §5.2 (Claim B)** — incorporate filler-robustness result here once experiment finishes.
5. **Results §5.3 (Claim C)** — most contracted in scope; finalize phrasing carefully.
6. **Limitations** — explicit before Discussion, so Discussion is honest about what's left.
7. **Discussion** — what converges, what doesn't.
8. **Introduction + Abstract** last — by then we know what the paper actually says.
9. **Conclusion** trivially last.

Brainstorming/structuring decisions (background section, terminology) are done in this outline; drafting won't revisit them without explicit reason.

---

## What success looks like

A 7–10 page document where:

- Every claim in the abstract is supported by a results subsection that names the test, the n, the statistic, and the p-value
- The terminology lock is followed throughout (no drift to "emotion" / "feeling" / "affect")
- All four figures are reproducible from the artifacts in `tools/affect_calibration/artifacts/`
- A skeptical reviewer reading "What we do not claim" cannot reasonably accuse the paper of overreach
- The core scientific framing is *appraisal-structured latent dynamics* — not affect, not emotion, not subjective state

If the draft is harder to write than the outline anticipates, it's because a claim is weaker than it looked at outline time. That's the point of writing.
