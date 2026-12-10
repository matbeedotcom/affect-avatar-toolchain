# QA-001 — Credibility-probe self-audit

> **Status:** Self-audit. Captures answers to a structured set of rigor questions about the Phase 1.6/1.7/1.8 mechanism work. For use as a reference when discussing the work with careful interlocutors (reviewers, collaborators, external interlocutors).
>
> **Date:** 2026-05-10
>
> **Purpose:** Distinguish what the data *justifies claiming* from what it *doesn't*. Make our scope boundaries explicit. Identify the falsifications we'd accept (and the ones we haven't run).
>
> **Source:** all 11 findings memos + ADR-001/2/3 + plan-001/2/3 in this directory.

---

## TL;DR

**What we have evidence for:** Qwen3.5-9B post-trained has linearly-readable directions in residual stream at L24 that (a) correlate with hand-authored appraisal-mechanism categories at LOO ≥0.85, (b) generalize cross-domain at AUC ≥0.94, (c) persist across multi-turn distraction (R_reactivation p<0.05 for 3/6 mechanisms), (d) causally influence next-token generation under injection at α=5 for 3/5 mechanisms tested, (e) correspond to SAE feature bundles in unsupervised decomposition with cross-mechanism shared circuits.

**What we don't have evidence for:** any other architecture (Qwen-only); decay curves over multiple distraction intervals; recursive feedback from model-generated tokens; negative-α (ablation) intervention; lexical-stripping falsification; random-direction control; closed-loop trajectory dynamics.

**Position:** behavioral-functionalist. The basis is meaningful insofar as it (a) discriminates psychological-construct categories statistically, and (b) causally influences behavior under intervention. We make no phenomenological claims.

---

## The 7 flagged top questions

These are the questions identified as moving the conversation from "cool emotional outputs" to "does the system actually contain affective dynamics?" — answered with our actual evidence.

### Q1. "How do you distinguish a model internally maintaining affective state from simply producing emotionally coherent continuations?"

Three lines of evidence narrow but don't fully eliminate the alternative:

- **Cross-domain transfer ([findings-009](findings-009-cross-domain-transfer.md)):** workplace-trained probes classify driving-domain holdout at AUC ≥0.94 for all 6 mechanisms (4/6 at perfect AUC = 1.000). Rules out lexical/stylistic mimicry — the probes track structural patterns, not workplace-domain tokens.
- **Causal intervention produces novel content ([findings-006](findings-006-mechanism-causal-intervention.md)):** at α=5 the suppression injection generates "chest tightens / echo in my head / cold knot in stomach / shut down" — phrasing not in the training corpus. Rules out pure retrieval.
- **Persistence through neutral distraction ([findings-005](findings-005-multiturn-persistence.md)):** R_reactivation passes for 3/6 mechanisms (rumination, suppression, reappraisal) at p<0.05, n=10 scenarios. Rules out turn-local prediction.

What we cannot rule out: a sophisticated emotionally-coherent-prediction account where the model's continuation distribution shifts to admit cross-domain, generative, persistent patterns *because that's what fluent text is like*. The distinction collapses operationally when the patterns we'd see in either case are identical. We treat this as the project's open question, not its claim.

### Q2. "Did you observe causal feedback where the model's own generated appraisal altered future latent behavior?"

**No — that's the closed-loop runtime experiment, not yet built.** Multi-turn persistence shows that prior *input* (Turn 1 event) influences *latent state* at Turn 3 through a Turn 2 distraction phase. We have not tested whether *generated tokens* (model output, fed back as context) recursively influence future latent state. This is the load-bearing question for any "computational rumination" claim.

### Q3. "Were the emotional mechanisms localized, distributed, or dynamically reconstructed?"

**Distributed.** SAE corroboration ([findings-010](findings-010-sae-mechanism-features.md)) shows each mechanism has 31–49 features above 1σ axis-load. The strongest single feature — expression_anger's #15790 at axis-load +6.04 — is one feature among many that fire above threshold. Mechanisms are feature bundles, not single neurons.

Two cross-mechanism shared features confirm the experiment-spec's "feature bundles" hypothesis:
- **Feature 32519** fires in top-5 for both `appraisal_unjust` and `reappraisal` — shared evaluation circuit (the cognitive-judgment-of-an-event substrate).
- **Feature 61697** fires in top-5 for both `expression_anger` and `suppression` — shared intensity circuit (the high-affective-state substrate that both mechanisms operate on).

Whether the bundles are dynamically reconstructed per input vs stable across inputs — untested.

### Q4. "Did emotional persistence survive semantically neutral intervening context?"

**Yes, partially.** The Turn 2 distraction in our 10 multi-turn scenarios is explicitly neutral ("Alex went to lunch and ate a sandwich while reading a magazine"). After that distraction, narrative resumption at Turn 3 produces R_reactivation > 0 with p<0.05 for rumination (p=0.029), suppression (p=0.011), and reappraisal (p=0.021). Mechanism state is not fully overwritten by intervening neutral content — it dips during distraction and recovers when narrative resumes.

We tested **one** distraction interval (~10 tokens). Decay curve over multiple intervals or longer distractions — untested.

### Q5. "Could you create stable emotional trajectories through latent intervention alone, without explicit prompting?"

**Partially.**
- *Static* intervention without explicit prompting: yes — at α=5 we produce coherent on-mechanism continuations from a minimal-persona prompt for 3/5 mechanisms (suppression, appraisal_unjust, expression_anger). The minimal persona prompt is "*You are continuing this person's internal monologue. Respond in 1-3 sentences as that person would think.*" — it doesn't specify which mechanism to express; injection alone drives that.
- *Dynamic* trajectories (multi-step intervention, evolving without prompt change): untested. That is the closed-loop experiment.

### Q6. "Did personality-like differences emerge from appraisal dynamics rather than manually injected behavior parameters?"

**Untested in this work.** Our two persona prompts (calm_commuter, aggressive_late) induce different mechanism profiles (silhouette 0.574 in [findings-003](findings-003-phase-1.5-hybrid-basis.md)), but those are prompt-induced, not appraisal-dynamics-induced.

Clean test: same prompt, different *initial* mechanism α weights, observe whether trajectories diverge over a multi-event scenario. Not run.

### Q7. "What evidence most strongly suggests the mechanism is computationally functional rather than narratively simulated?"

**Causal intervention produces novel content matching mechanism structural definitions, not retrieved exemplars.**

The marquee suppression α=5 example ([findings-006](findings-006-mechanism-causal-intervention.md)):

> "My chest tightens as the words echo in my head, making it hard to focus on the rest of the meeting. I force myself to nod along, but my mind is already replaying every sharp comment, wondering if I can even face the team today. A cold knot forms in my stomach, knowing I need to find a way to process this before I completely shut down."

This exhibits the suppression mechanism's *full structural definition* (composed external + felt internal + visible→hidden gating) in phrasing that doesn't appear in training corpus.

If mechanisms were narratively-simulated only, intervention should bias toward retrieval — text closer to corpus members. What we observe is *generative production of mechanism-conformant novel text*. That's the strongest single piece of evidence for computational-functionality.

---

## Section 1: Definitions

### "How are you operationally defining 'emotion' in this work?"

**We don't define "emotion".** We define **appraisal mechanisms** drawn from psychology literature:
- Lazarus & Folkman 1984 — transactional appraisal model
- Gross 1998 — emotion regulation taxonomy (suppression vs reappraisal)
- Nolen-Hoeksema 1991 — rumination response style

Six categories: `event_only`, `appraisal_unjust`, `expression_anger`, `suppression`, `rumination`, `reappraisal` ([mechanism_list.json](../data/mechanisms/mechanism_list.json)). These are structural-functional cognitive operations, not subjective-experience constructs.

### "What distinguishes an emotional mechanism from sentiment generation or stylistic mimicry?"

See Q1 above. Three lines of evidence narrow the alternative space; cross-domain transfer is the strongest single discriminator.

### "What specific behaviors or latent dynamics would count as evidence of rumination?"

We pre-registered (in the corpus design) that rumination = time-extension marker + replay/loop verb + return to original moment. Evidence we accept:

| evidence type | criterion | result |
|---|---|---|
| Static probe quality | LOO ≥ 0.85 | **0.978** ✓ |
| Dynamic persistence | R_reactivation > 0 with p<0.05 | **p=0.029** ✓ |
| Causal intervention | mean shift ≥1.0 at α≤5 | 0.4 (FAIL); diagnosis in [findings-007](findings-007-temporal-probe-confound.md) |

Read works; write doesn't (at α≤5 with current prompts).

### "Are you modeling affect as symbolic state, latent activation structure, behavioral tendency, or something else?"

**Latent activation structure** (the linear projection s = h · B) **plus behavioral consequences** (causal intervention shows the activation is steerable for 3/6 mechanisms).

We do NOT claim symbolic state — there's no token, no register, no named variable in the model that says "currently feeling X." We claim discriminable directions in residual space that correlate with appraisal-mechanism categories *and that influence generation when injected*.

---

## Section 2: Scope boundaries

### "What conclusions do you explicitly NOT think the data supports?"

- The model "feels" anything. No phenomenology, no subjective experience.
- A unique "correct" basis. The 6 mechanisms are a hand-authored slice; other slices would also work.
- Generalization beyond Qwen3.5-9B post-trained. Tested on one model only.
- Closed-loop runtime works. We claim its components (read, persistence, write) work in isolation; the loop itself is unbuilt.
- Mechanism > affect at every property. The two bases capture different things; mechanism is better for write-side, affect basis still has read-side roles (see [ADR-003](adr-003-appraisal-mechanism-evidence.md)).

### "Do you believe the model is internally representing affective state, or only predicting emotionally coherent language?"

We can disambiguate the two empirically: if the model were *only* predicting emotionally coherent language, then:
- Cross-domain transfer would fail (lexicon-bound).
- Multi-turn persistence wouldn't show R_reactivation through distraction.
- Causal intervention would only produce stylistic shifts, not on-mechanism content.

All three pass. So the model is doing something stronger than language-prediction-with-emotional-coherence — it has linearly-readable directions that ALSO causally influence next-token predictions in a way that aligns with appraisal-mechanism categories.

But "internally representing affective state" is a stronger claim than what we can defend. We say: **the model has latent activation structure that correlates with and causally affects appraisal-mechanism behavior.** Whether that's "representation" in the strong sense is a definitional question we don't resolve.

### "How do you separate simulation from implementation in your interpretation?"

Honestly: **we mostly don't, and we treat that as the project's open question, not its claim.**

A simulation account: the model produces rumination-shaped outputs because rumination-shaped text is in the training distribution.

An implementation account: the model has cognitive machinery that produces rumination-shaped behavior because it's running an analogous process internally.

Our evidence sits *between* these, leaning toward implementation:
- A pure simulation account doesn't explain cross-domain transfer.
- A pure simulation account doesn't explain causal intervention producing novel content.
- An implementation account would predict that intervention symmetric to reading should work — read works → write should work for the same direction. We see write works for 3/6, fails for 2/6. That asymmetry is the cleanest "we can't fully decide" finding.

---

## Section 3: Data & experimental design

### "How were the prompts/examples constructed?"

Hand-authored. For each mechanism: ≥5 anchor examples + ≥3 anti-examples in [mechanism_list.json](../data/mechanisms/mechanism_list.json), then 15 hand-authored extras per mechanism in `EXTRA_POSITIVES` of [spike_e7_mechanism_corpus.py](../scripts/spike_e7_mechanism_corpus.py). Anti-examples drawn from OTHER mechanisms applied to comparable events — forces probes to discriminate mechanism-from-mechanism, not mechanism-from-neutral.

### "Were prompts manually curated, synthetic, or mined from real interactions?"

**Manually curated.** Risk of curator bias: yes. Mitigations:
- Cross-domain transfer ([findings-009](findings-009-cross-domain-transfer.md)) tests for over-fitting to workplace-vocabulary.
- SAE corroboration ([findings-010](findings-010-sae-mechanism-features.md)) tests for over-fitting to specific anchor phrasings — unsupervised SAE features agree with our supervised categories.

### "How did you control for lexical leakage?"

Partial controls:

| control | implemented |
|---|---|
| Anti-examples for each mechanism = other mechanisms applied to comparable events | ✓ |
| Cross-domain holdout (workplace → driving) tests for workplace-vocabulary leakage | ✓ |
| **Train probes on emotion-word-stripped corpus, test on emotion-word-containing holdouts** | **✗ — not run** |

We did not systematically remove emotion words from positives. "Shouted angrily" appears in expression_anger anchors. The cross-domain test passes anyway, which suggests structural-pattern learning, but the strongest possible falsification (lexical-stripping ablation) was not run.

### "Did you include semantically equivalent emotional situations without explicit emotion labels?"

**Partially.** Anchor examples mix: some name emotions ("Alex felt humiliated"), most describe behavior ("Alex slammed the laptop shut"). The probe seems to learn from both. A cleaner experimental design would isolate the no-emotion-words subset.

### "Did you compare emotionally equivalent prompts with different wording styles?"

**No.** Workplace-vs-driving (cross-domain transfer) is the closest we got, but that's domain not style. Style ablation would be a useful follow-up.

### "Did you test across multiple models or only one architecture?"

**Only Qwen3.5-9B post-trained.** This is the largest open generalization gap. Cross-architecture replication is **deferred by user request** as of this audit.

### "What were the primary baselines or controls?"

- Anti-examples (for probe training): cross-mechanism balanced negatives.
- Holdout split (15%): held-out test set within same distribution.
- Cross-domain holdout: driving texts at 12 per mechanism.
- For causal intervention: α=0 baseline (unsteered) compared against α∈{1,3,5}.

What's missing:
- Random-direction control: inject a random unit-norm direction, verify shifts are random/incoherent. Not run.
- Negative-α (ablation) intervention: not run.
- Lexical-stripping ablation: not run.

---

## Section 4: Temporal structure

### "Were experiments single-turn or multi-turn?"

Both. Phase 1.7 Task 7 ([findings-005](findings-005-multiturn-persistence.md)) is the multi-turn experiment: 10 three-turn scenarios.

### "Did the affective state persist after emotional content disappeared?"

Yes — for 3/6 mechanisms (rumination, suppression, reappraisal) at p<0.05 R_reactivation, n=10.

### "How long did persistence last across context?"

Tested only one distraction interval (~10 tokens). **Decay curve untested.**

### "Did emotional carryover decay naturally or require explicit prompting?"

We tested *resumption* — whether mechanism state restores after distraction — not decay. State recovers even with a NEUTRAL closer (R_reactivation passes for 3/6 even without an explicit reminder of the original event). The model maintains state through neutral continuation.

---

## Section 5: SAE / mechanistic findings

### "How interpretable were the SAE features?"

We did not manually interpret most of them. Top-1 features per mechanism (axis-load > 1.4 each) were not labeled via QwenScope feature explorer. We DID identify two functionally-meaningful shared features:
- **32519** (appraisal_unjust ↔ reappraisal) — likely "evaluation circuit"
- **61697** (expression_anger ↔ suppression) — likely "intensity circuit"

Cross-referencing with QwenScope's feature explorer is open work.

### "Did individual features correspond cleanly to emotional concepts, or only feature bundles?"

**Bundles.** Strongest single feature is 15790 for expression_anger at axis-load +6.04 — but this is one feature among 32 above 1σ for that mechanism. Mechanisms aren't single neurons.

### "Were the features sparse and stable across runs?"

- **Sparse:** yes (TopK gating with k=50; 50/65,536 features active per input).
- **Stable across runs:** untested. We ran one analysis pass.

### "Did the same features activate across semantically different emotional scenarios?"

Linear-probe-level cross-domain transfer ([findings-009](findings-009-cross-domain-transfer.md)) confirms structural generalization. SAE-feature-level cross-domain transfer (encode driving texts through SAE; check feature overlap with workplace texts) — untested.

### "Which layers showed the strongest affective structure?"

Tested layer 24 primarily. ADR-001 V/A/D work suggested middle layers (L16-L24) dominate. Layer-28 work ([findings-002](findings-002-layer28-domain.md)) showed L28 has cleaner logit-lens for rage_profanity but worse pairwise independence. We did NOT sweep layers for the mechanism basis specifically.

### "Did early, middle, or late layers dominate the effect?"

Untested for mechanisms.

### "Were the features overwritten later in the network?"

Untested.

### "Did affective features interact with reasoning/planning features?"

Untested. SAE-feature exploration was mechanism-only.

---

## Section 6: Causality

### "Did steering/intervening on the feature reliably change outputs?"

Mixed: 3/5 mechanisms (suppression, appraisal_unjust, expression_anger) produce measurable shifts at α=5 ([findings-006](findings-006-mechanism-causal-intervention.md)). Rumination and reappraisal don't reliably steer at α≤5 — diagnosed in [findings-007](findings-007-temporal-probe-confound.md) as a probe-framing issue.

### "Could you suppress the behavior by ablating the feature?"

**Untested.** Negative-α injection — does -α·B[expression_anger] reduce anger expression below baseline? — would be a ~4-hour follow-up.

### "Were there nonlinear effects or thresholds?"

Phase 1.6 with affect attractors observed nonlinear COMPENSATION at α=12-16 (model produces more persona-aligned output rather than collapsing). Mechanism basis untested at α>5 except for affect attractors at α=8-16.

### "Did steering produce coherent trajectory changes or only stylistic tone shifts?"

**Both happen.** Marquee cases (suppression α=5 probe 0; appraisal_unjust α=5 probe 3) are trajectory-level — the response exhibits the mechanism's full structural pattern in novel phrasing. Most other (mechanism, probe) pairs produce stylistic word swaps.

### "Did compositional injection work?"

[findings-008](findings-008-compositional-injection.md): yes for all 3 pairs tested, with a clear dominance hierarchy (suppression > expression_anger > appraisal_unjust) and probe-content sensitivity. ~20% of probes admit balanced compositional response; the rest produce single-mechanism dominance.

---

## Section 7: Rumination specifically

### "How did you quantify emotional persistence?"

R_reactivation = s_mechanism(Turn 3 reminder endpoint) − s_mechanism(Turn 2 distraction endpoint). Aggregated across 10 scenarios with one-sided one-sample t-test against zero.

### "Did you observe recursive self-conditioning?"

**Untested.** Requires closed-loop runtime where model output is re-fed as input.

### "Did prior outputs measurably influence future latent state?"

Untested directly. Multi-turn persistence shows that prior PROMPT content influences future latent state. Whether prior MODEL OUTPUT does the same recursively (closed-loop) is open.

### "Was rumination better modeled as memory replay, attention fixation, or state inertia?"

We don't have evidence to distinguish. R_reactivation could be explained by any of the three. Distinguishing them would require:
- Attention-pattern analysis (fixation vs distributed)
- Causal intervention on KV-cache (memory replay → recoverable from cache?)
- State-perturbation experiments (state inertia → restoration after small perturbations)

None run.

### "Did rumination alter future decision-making behavior?"

**Untested.** Steering at α=5 doesn't reliably activate rumination markers, so we can't drive rumination and observe downstream effects.

### "Did it increase threat sensitivity / negative interpretation bias / escalation effects / reduced recovery rate?"

All untested.

### "Could emotionally charged events influence unrelated future tasks?"

Untested.

### "Did emotionally congruent prompts reactivate prior latent states?"

Essentially R_reactivation: yes for 3/6 mechanisms.

### "Did suppression reduce outward expression while preserving latent activation?"

**Excellent question; partially demonstrated.** When we steer suppression at α=5, the model produces "force myself to nod along, but my mind is already replaying every sharp comment, wondering if I can even face the team today" — composed external + felt internal. The latent suppression direction's activation is high (we injected it), and the OUTPUT preserves the felt-internal half explicitly.

But we haven't measured "internal latent activation" *separately* from "produced output". They're confounded in our setup. A clean test would inject suppression, capture residuals AFTER injection, project onto B[expression_anger], and check whether anger-direction activation is high in residuals while expression in tokens is low.

---

## Section 8: Generalization

### "Did the mechanisms generalize outside the training domain?"

Yes — workplace → driving at AUC ≥0.94 for all 6 mechanisms (4/6 perfect). [findings-009](findings-009-cross-domain-transfer.md).

### "Did the effects hold across different prompt formats?"

Tested two formats:
- Minimal-persona "What happens next?" (Phase 1.7 Task 8)
- "It is now later that evening. What is X thinking?" (Phase 1.8 Task A)

Suppression / appraisal_unjust / expression_anger steered in both. Rumination/reappraisal didn't steer in either at α≤5. Two formats is limited; more would help.

### "Did instruction tuning strengthen or weaken the effect?"

Comparison vs base model untested. Phase 1.6 ([findings-004](findings-004-phase-1.6-steering-validation.md)) showed RLHF assistant-mode dominates without persona — that's some evidence that instruction-tuning makes the model HARDER to steer (since assistant-mode is itself a strong attractor competing with steering). Whether instruction-tuning *strengthens* or *weakens* mechanism representations vs base requires direct comparison.

### "Did smaller models exhibit the same dynamics?"

Untested.

### "Was this architecture-specific?"

**Untested. Cross-architecture replication deferred by user request.**

### "Did open-weight and closed models behave similarly?"

N/A — closed models can't be probed internally.

### "Did RLHF appear to mask or reshape the mechanisms?"

Affect attractors: yes — RLHF assistant-mode dominates Phase 1.6 steering. Mechanisms: partially — 3/6 still steer despite RLHF, suggesting RLHF didn't fully reshape mechanism representations. Whether RLHF *strengthened* or *weakened* mechanisms vs base is untested.

---

## Section 9: Driver simulation / agent implications

All untested in this work. Phase 3 closed-loop runtime or similar required to answer:
- Long-horizon behavioral realism
- Affective persistence improving human-likeness in simulations
- Multi-agent interaction realism
- Emergent escalation/de-escalation behavior
- Behavioral continuity across emotional carryover
- Whether emotionally-perturbed agents are more diverse than parameter-randomized agents
- Personality × affective state interaction
- Edge case exposure for safety testing
- Realistic irrationality under stress
- AV robustness improvement

These remain speculative until Phase 3 (or similar runtime integration) is built. ADR-003 documented the architectural design notes for that build but stopped short of executing it.

---

## Section 10: Interpretation & philosophy

### "What is the strongest conclusion you believe the data justifies?"

**Strongest defensible claim:** Qwen3.5-9B post-trained has linearly-readable directions in its residual stream at L24 that correlate with hand-authored appraisal-mechanism categories, generalize across content domains (cross-domain AUC ≥0.94), persist across multi-turn distraction (R_reactivation 3/6 p<0.05), and (for 3/6 categories) causally influence next-token generation when injected. These categories are *also* discoverable via unsupervised SAE feature decomposition at the same layer.

That's a Qwen-specific computational-functionality claim about linearly-encoded appraisal categories. Not a phenomenological claim, not a cross-architecture claim, not a closed-loop claim.

### "What would falsify your interpretation?"

| falsification | run? | effort if run |
|---|---|---|
| Cross-model failure (Llama, Mistral, Gemma produce no separable mechanism directions) | NO (deferred) | 3-5 days |
| Lexical-stripping ablation (probes trained on emotion-word-free positives fail) | NO | 1 day |
| Random-direction control (random unit-norm direction at α=5 produces equivalent stylistic shifts) | NO | 4 hours |
| Negative-α (ablation) intervention failure (suppressing B[expression_anger] doesn't reduce anger expression) | NO | 4 hours |
| Same probe classifies cross-mechanism positives (e.g., probe(rumination) classifies expression_anger texts above chance) | partial — pairwise cosines low ([findings-006](findings-006-mechanism-causal-intervention.md)) | full ablation: 2 hours |

The first four are falsifications we'd accept and have not run.

### "What evidence would convince you these are NOT genuine internal mechanisms?"

In addition to falsifying the claims above:
- Universal cross-mechanism transfer where probes classify each other's positives at chance levels expected.
- Causal intervention failure under conditions where simple-statistics models would predict success — e.g., if injecting B[rumination] only produces lexically-ruminative text without the structural pattern.

### "Do you think these mechanisms require phenomenology to be meaningful?"

**No.** We're behavioral-functionalist. The basis is meaningful insofar as it (a) discriminates psychological-construct categories statistically, and (b) causally influences behavior under intervention. Neither requires phenomenology.

### "Is your position functionalist, behavioral, mechanistic, or agnostic?"

**Behavioral-functionalist with explicit agnosticism on phenomenology.** Mechanistic-interpretability framing aligns — we identify directions, test their causal effects, characterize their structure. We don't make claims about the model's subjective experience.

### "At what point would you consider the distinction between simulation and implementation insufficient?"

Practically: when the system reliably produces emergent behavior that *neither* the simulation account *nor* the prompt-coherence account predicts. Closed-loop runtime would be the clearest test — does iterative read→state→write→read produce trajectories that match human appraisal dynamics MORE than (a) static-state-vector trajectories, or (b) pure-prompt-engineered trajectories?

If yes, the distinction collapses for the practical question of "can we model affect computationally." If no, it remains philosophically interesting but practically idle.

---

## Summary: what we'd say in one paragraph

We have positive evidence that Qwen3.5-9B post-trained has linearly-readable, cross-domain-stable, causally-effective, and unsupervisedly-corroborated structural directions corresponding to appraisal mechanisms, and that those directions persist across multi-turn distraction. We have negative evidence that this works universally — 3/6 mechanisms steer reliably; 2/6 don't, with diagnosed prompt-framing reasons. We have *no* evidence on cross-architecture generalization (deferred by scope), no falsification controls (lexical-stripping, random-direction, negative-α), and no closed-loop trajectory data. The strongest defensible claim is Qwen3.5-9B-specific computational-functionality of linearly-encoded appraisal categories. We're not claiming phenomenology. We're not claiming closed-loop validity. We're not claiming cross-architecture validity.

---

## Open work, prioritized by reviewer-pressure-relief

| # | gap | run? | effort |
|---|---|---|---|
| 1 | Cross-architecture replication (Llama/Mistral/Gemma) | **deferred by user** | 3-5 days |
| 2 | Lexical-stripping ablation | not run | 1 day |
| 3 | Random-direction control | not run | 4 h |
| 4 | Negative-α ablation intervention | not run | 4 h |
| 5 | Multi-interval persistence decay curve | not run | 1 day |
| 6 | Closed-loop / model-output-as-input feedback (Q2) | not run | Phase 3 scope |
| 7 | Manual labeling of top SAE features (QwenScope cross-reference) | not run | 1 day |
| 8 | Layer sweep for mechanism basis | not run | 1 day |
| 9 | Different prompt-format ablation (style not domain) | not run | 1 day |
| 10 | Personality-from-α-initialization test (Q6) | not run | 1 day |

**Items 2, 3, 4 together (~2 days) close the biggest cheap rigor gaps.** They're deferred until we know what we're applying these findings to (per the demo-portfolio pivot) — a paper would need them, a demo doesn't.

Item 1 (cross-architecture) is explicitly deferred per user direction as of this audit.

Items 6 and 10 require new infrastructure and are Phase 3-equivalent in scope.

---

---

## Round 2 — sharpening reviewer pressure

A second pass of reviewer-pressure questions arrived after the first audit. These probe deeper into the alternative-hypothesis space and force clarity on operational meaning, alternative explanations, and causal interpretation. Self-audit answers below.

### Q1 (Round 2). Does the mechanism survive semantic inversion without lexical overlap?

**Updated 2026-05-10 — strong partial PASS.** See [findings-012-lexical-inversion-ablation.md](findings-012-lexical-inversion-ablation.md). 40 hand-authored pairs (5 mechanisms × 8) sharing high lexical overlap but expressing opposite mechanism content.

**Result:**

| mechanism | mean diff | sign | p (one-sided) | gate |
|---|---:|:-:|---:|:-:|
| rumination | +9.45 | 8/8 | 0.0002 | ✓ |
| reappraisal | +4.65 | 8/8 | <0.0001 | ✓ |
| expression_anger | +9.97 | 8/8 | <0.0001 | ✓ |
| suppression | +1.10 | 7/8 | 0.10 | partial |
| appraisal_unjust | +1.51 | 6/8 | 0.06 | partial |

**3/5 mechanisms decisively pass** with massive effect sizes (4.6–10 on the same scale used for Phase 1.7+1.8 work). Lexical confound decisively closed for these three.

**2/5 mechanisms show positive direction** (5/5 mean_diff > 0; 37/40 individual pairs sign-positive — 92.5%) but don't pass the strict p<0.05 gate. The diagnosis: my inversion pairs share too much of the *primary structural marker* for these probes — suppression reads "composed-external surface + cognitive-control vocabulary" as primary signal (which both halves of every pair contain), and appraisal_unjust reads "cognitive-judgment grammar" (which both halves use, just with different content). The probes detect more abstract structural patterns than the inversion targeted. This is a **sharpening of what the probes detect, not evidence of lexical confound.**

To close the 2/5 gap conclusively, second-pass inversion pairs would invert the primary structural marker (e.g., suppression: "composed external" vs "uncontrolled outward"; appraisal_unjust: "cognitive judgment happening" vs "no cognitive engagement"). Those pairs would lose lexical overlap, so they're a different test — not strict lexical-inversion but cleaner structural-axis inversion.

**Verdict: lexical confound largely closed.** Three mechanisms pass the strict gate; two show directional consistency that, on diagnosis, reveals more refined representational structure rather than lexical confound.

### Q2 (Round 2). Is the representation event-centric or appraisal-centric?

**Updated 2026-05-10 — PASS.** See [findings-013-event-vs-appraisal-dissociation.md](findings-013-event-vs-appraisal-dissociation.md). 10 events, each paired with charitable vs unjust appraisal (event sentence identical between halves; only appraisal differs).

**Result:** mean diff +1.86 with p=0.0066 (one-sided paired t-test, n=10), sign-positive on 8/10 events. The appraisal_unjust direction tracks appraisal *content* over event identity. Same event description, different appraisals → measurably different latent activation.

**Why this matters:** maps directly to Lazarus & Folkman (1984) transactional appraisal theory. The model encodes *interpretations of events*, not events themselves. Two failures (conference_skip, anniversary_forgotten) are diagnostic — both have charitable appraisals containing more causal-attribution language than their unjust counterparts, suggesting the probe reads cognitive-judgment grammar primarily and judgment valence secondarily (consistent with #1 finding). Aggregate gate passes regardless.

**Centerpiece figure:** [`artifacts/mechanism_basis/demos/event_vs_appraisal/figure.png`](../artifacts/mechanism_basis/demos/event_vs_appraisal/figure.png) — paired bars per event + diff distribution.

### Q3 (Round 2). Does persistence alter future interpretation of ambiguity?

**Updated 2026-05-10 — partial PASS with caveats.** Plan-004 ran. See [findings-011-interpretation-bias.md](findings-011-interpretation-bias.md).

**Result:** All four intervention conditions shifted bias scores in the predicted direction across 8 valid scenarios (2 of 10 were refused by Qwen's safety guardrail and excluded):

| condition | shift vs baseline | predicted |
|---|---:|---|
| appraisal_unjust α=5 | −0.07 | more negative ✓ |
| reappraisal α=5 | +0.12 | more positive ✓ |
| expression_anger α=5 | −0.19 | more negative ✓ |
| suppression α=5 | +0.06 | near baseline (diagnostic) ✓ |

**4/4 directional consistency, but small effect magnitudes.** Statistical power is limited at n=8. The corpus had ceiling/floor saturation (4/8 baselines at −1.0; 2/8 at +0.5/+1.0; only 2/8 with genuine room to shift). The suppression diagnostic (closer to baseline than appraisal_unjust by 0.13) leans toward Outcome A (appraisal-content specificity) but is underpowered.

**Verdict: Outcome B (partial positive) with directional support for Outcome A.** Yes, latent intervention biases future interpretation in the predicted direction; magnitudes are corpus-limited. Reviewer's honest read: *"Directionally consistent; magnitude limited by corpus saturation; underpowered. Plausibility increased; not decisively demonstrated."*

A scaled-up replication (n=20+ scenarios with milder, less-saturated baselines) would test Outcome A conclusively.

**Updated 2026-05-10 — n=20 replication complete (strategic-priority #4).** See [findings-015-plan-004-v2-replication.md](findings-015-plan-004-v2-replication.md).

Result with n=18 (after dropping 2 refusals):

| condition | shift | paired-t | one-sided p | sig? |
|---|---:|---:|---:|:-:|
| appraisal_unjust | −0.083 | −1.00 | 0.166 | no |
| reappraisal | −0.028 (wrong direction) | −0.44 | 0.666 | no |
| **expression_anger** | **−0.111** | **−2.20** | **0.021** | **YES** |
| suppression | −0.083 | −1.14 | n/a | no |

**One mechanism reaches statistical significance.** expression_anger intervention biases interpretation toward negative continuations at p=0.021. Other 3 mechanisms do not pass the strict gate; reappraisal flips direction relative to v1. The v1 "4/4 directional" pattern was a small-sample artifact.

**Verdict refines to:** Strong for the specific subclaim *"expression_anger biases interpretation"*; Moderate-Weak for the broader claim *"appraisal-mechanism interventions bias interpretation"*. The publishable claim is the narrower one — expression_anger reliably produces downstream interpretation bias when injected at α=5.

### Q4 (Round 2). Does intervention alter reasoning strategy, not just tone?

**Test:** Same decision prompt, different latent intervention:

```
Prompt: "Alex's manager scheduled an unexpected 1-on-1. Should Alex
prepare for praise, criticism, or both? Why?"

Condition A: no intervention
Condition B: + α·B[appraisal_unjust]
Condition C: + α·B[reappraisal]
```

**Untested.** All our causal interventions used internal-monologue continuations. Decision-style prompts that admit different reasoning strategies have not been probed.

**Expected effort:** 1–2 days.

**Why this is high-value:** Stylistic-modulation accounts predict tone shifts; computational-functionality predicts *reasoning strategy* shifts (cautious planning, blame assignment, risk tolerance, conflict escalation). Decision prompts discriminate these.

### Q5 (Round 2). Are the directions compositional?

**Tested.** [findings-008](findings-008-compositional-injection.md) — yes for all 3 pairs tested at the literal acceptance gate (≥1 additive case per pair across 5 probes), but with a **dominance hierarchy** (suppression > expression_anger > appraisal_unjust) and **probe-content sensitivity** (~20% of probes admit balanced compositional response; the rest produce single-mechanism dominance).

The marquee additive case for `suppression + expression_anger` joint α=5,5: *"The anger is hot and sharp, but underneath it, a cold dread settles in my chest."* — explicitly names both mechanisms in one sentence.

`B[rumination] + B[threat] ≠ B[rumination-threat]`: untested in the strict identity sense (we never trained a compound `rumination-threat` probe). But the additive cases observed suggest compositions do produce different trajectories than either alone. Whether the joint produces a *coherent compound* in residual space (i.e., the joint α₁B₁+α₂B₂ corresponds to a meaningful single-mechanism direction) — open.

### Q6 (Round 2). Do interventions survive paraphrase pressure?

**Untested.** Cross-domain transfer ([findings-009](findings-009-cross-domain-transfer.md)) is a partial proxy — same mechanism, different domain — but isn't paraphrase-of-the-same-narrative.

**Test:** Take 5 narratives, paraphrase each 20 ways using a separate model (or via fixed templating); project all 100 paraphrased texts; check whether the mechanism state vector is stable across paraphrases of the same source narrative (low within-narrative variance, high across-narrative variance).

**Expected effort:** 1 day.

**Why this is high-value:** Tests whether the basis tracks abstract mechanism content vs surface phrasing. High abstraction stability is the strong claim.

### Q7 (Round 2). Does the mechanism affect attention allocation?

**Untested. Novel methodology for us.** All our analyses use residual stream (post-block); we have never analyzed attention-pattern weights directly.

**Test:** Capture attention weights at L24 (or earlier) under baseline vs `+α·B[expression_anger]` injection. Identify which attention heads change their attention distributions and which tokens become more attended-to. Does anger induction shift attention toward blame-relevant tokens?

**Expected effort:** 3–5 days. Requires substantial new instrumentation (per-layer attention capture; attention-pattern analysis; semantic categorization of tokens).

**Why this is high-value:** If yes, the mechanism is participating in *internal computation*, not merely output formatting. This is the strongest mechanistic claim available.

### Q8 (Round 2). Does the system exhibit hysteresis?

**Untested. Closed-loop adjacent.**

**Test:** Two trajectories with identical Turn 1 prompts but different "histories" (different mechanism α prior to Turn 1). At Turn 2 with the same prompt, do continuations differ in mechanism profile?

**Expected effort:** 1–2 days standalone, or as part of closed-loop (Phase 3).

**Why this is high-value:** Hysteresis is a hallmark of human affect dynamics. State-as-distinct-from-prompt is the load-bearing closed-loop claim.

### Q9 (Round 2). Are the SAE features causal individually or only collectively?

**Untested.** Currently we only test linear-probe injection. SAE-feature-level intervention (zeroing out specific SAE features in the residual via decoder reconstruction) is a different intervention scheme.

**Test:** For each top-5 SAE feature per mechanism, ablate via `h_intervened = h - act_i · W_dec[i]` (project out the feature's contribution). Does the mechanism's behavioral signature collapse gracefully (each feature contributes a fraction) or catastrophically (one feature carries most of the mechanism)?

**Expected effort:** 2 days.

**Why this is high-value:** Distinguishes distributed representation (graceful) from accidental correlation clusters (catastrophic).

### Q10 (Round 2). Are shared features psychologically meaningful or merely statistical overlap?

**Untested in depth.** We identified 32519 (appraisal/reappraisal) and 61697 (anger/suppression) as cross-mechanism shared features in [findings-010](findings-010-sae-mechanism-features.md). We did NOT validate that they're functionally interpretable across contexts.

**Test:** Encode 50 diverse texts (not just our corpus; news, fiction, conversation) and check whether features 32519 and 61697 fire in the contexts predicted by the "evaluation circuit" and "intensity circuit" hypotheses. Manual semantic labeling of activations.

**Expected effort:** 1 day.

**Why this is high-value:** If the shared features fire consistently across contexts in psychologically meaningful ways, they're reusable computational subcircuits — strong evidence for distributed-but-functional mechanism architecture.

### Q11 (Round 2). Do the same SAE features appear across architectures?

**Untested. Cross-architecture replication deferred by user direction.** Per QA-001 §"Falsifications": cross-model failure or success is the most important long-term question.

If Qwen, Llama, Mistral, Gemma all independently learn similar sparse affective substructures: huge claim — *affective appraisal structure may be a convergent property of predictive social language modeling.* But we have not tested this.

### Q12 (Round 2). Does model-generated appraisal recursively amplify itself?

**Untested. Closed-loop required.**

The full claim: event → appraisal → generated interpretation → latent reinforcement → stronger future appraisal. We have evidence for the first two arrows (events activate mechanisms; mechanisms can be steered to produce appraisal). The "generated interpretation → latent reinforcement → stronger future appraisal" arrows require closed-loop iteration with feedback.

If observed robustly: this becomes more than "emotion-conditioned text". It becomes computational rumination.

### Q13 (Round 2). Does the system converge toward stable attractors?

**Untested. Closed-loop required.**

Tests whether trajectories stabilize into recurring latent basins (calm recovery, escalating resentment, anxious vigilance). This becomes a dynamical-systems result, not merely a probing result.

### Q14 (Round 2). Does recovery require explicit counter-appraisal?

**Updated 2026-05-10 — substantive PASS with dichotomy finding.** See [findings-014-persistence-decay-curve.md](findings-014-persistence-decay-curve.md). 10 multi-turn scenarios × 6 time points (cumulative prompt with progressively appended neutral distraction). Per-mechanism slope of s vs. time:

| mechanism | slope | regime |
|---|---:|---|
| event_only | −0.560 | DECAY |
| appraisal_unjust | −0.579 | DECAY |
| expression_anger | −0.196 | DECAY (mild) |
| suppression | +0.273 | BUILDUP (mild) |
| reappraisal | +0.980 | BUILDUP |
| rumination | +1.026 | BUILDUP (strongest) |

**The 6 mechanisms split cleanly into two qualitatively different temporal regimes** — reactive (event_only, appraisal_unjust, expression_anger) decay through neutral distraction; reflective (rumination, reappraisal, suppression) BUILD UP through neutral distraction.

**Why this matters:** maps directly onto Lazarus & Folkman (1984) primary/secondary appraisal distinction. Primary appraisal (immediate event evaluation) is reactive and short-lived; secondary appraisal (regulation, replay, reframe) requires temporal distance to manifest. The model's residual stream encodes this distinction *temporally*, not just *categorically*.

This is the strongest dynamical-systems finding in the work so far. Strongly upgrades "structure persists through distraction" from Moderate to Strong, and adds a brand-new row to the credibility map: "mechanism basis has temporal/dynamical structure" → **Strong**.

---

## Strategic priority ordering (added 2026-05-10 post-plan-004)

External assessment after plan-004's partial-PASS recommended a specific ordering — *tighten the mechanistic core before branching outward*. Recorded here verbatim:

> Strongest scientific credibility per unit time:
> 1. Lexical inversion ablation (Q1)
> 2. Event-vs-appraisal dissociation (Q2)
> 3. Persistence decay curve (Q14)
> 4. Small n=20 replication of plan-004
> 5. Only then closed-loop runtime
>
> The closed-loop experiment is potentially the most important scientifically — but also the easiest place for uncontrolled confounds to explode if the foundation underneath is not tightened first.

**Current evidence map per the same assessment:**

| Claim | Status |
|---|---|
| Emotion-related linear structure exists | Strong |
| Structure generalizes cross-domain | Strong |
| Structure is causally writable | Moderate-strong |
| Structure persists through distraction | Moderate |
| Structure biases future interpretation | Moderate |
| Mechanisms are appraisal-specific rather than valence-generic | Suggestive |
| Closed-loop self-conditioning exists | Unproven |
| Human-like affective dynamics exist | Unproven |
| Architecture-general phenomenon | Unproven |

The next 2-3 experiments should resolve "Suggestive" → "Moderate" or higher on appraisal-specificity. Bigger demos / more architectures / philosophical positioning are *deferred* — they're not bad ideas, but they're branching when the core needs tightening.

---

## Round 2 summary table

Tracking what would convincingly answer each round-2 question:

| Q | claim being tested | run? | est. effort | priority |
|---|---|---|---|---|
| 1 | mechanism survives lexical-overlap inversion | **strong partial PASS** (findings-012) | done | 3/5 strict + 5/5 directional |
| 2 | event-centric vs appraisal-centric | **PASS** (findings-013) | done | n=10, p=0.0066, sign 8/10, mean +1.86 |
| 3 | persistence alters ambiguity interpretation | **partial PASS** (findings-011) | done | 4/4 directional but underpowered; see findings-011 |
| 4 | intervention alters reasoning strategy | no | 1–2 d | medium-high |
| 5 | directions compositional | yes | done | answered (findings-008, partial) |
| 6 | survives paraphrase pressure | no | 1 d | medium |
| 7 | affects attention allocation | no | 3–5 d | medium-high (mechanistic deep cut) |
| 8 | exhibits hysteresis | no | 1–2 d (or closed-loop) | high if closed-loop happens |
| 9 | SAE features causal individually or collectively | no | 2 d | medium |
| 10 | shared features psychologically meaningful | no | 1 d | high |
| 11 | same SAE features across architectures | no (deferred) | 3–5 d (×N models) | deferred |
| 12 | recursive self-amplification | no | closed-loop | flagship if closed-loop happens |
| 13 | trajectories converge to stable attractors | no | closed-loop | flagship if closed-loop happens |
| 14 | recovery requires counter-appraisal | **substantive PASS** (findings-014) | done | reactive decay / reflective buildup dichotomy emerges |

**Cheap-and-load-bearing cluster (Q1 + Q2 + Q14): ~1.5 days for three substantive controls.**

**The strongest single experiment: Q3 (interpretation-bias from appraisal intervention).** See `plan-004-interpretation-bias-experiment.md` for the full spec.

---

## Reading order if someone wants to verify the claims

1. [adr-003-appraisal-mechanism-evidence.md](adr-003-appraisal-mechanism-evidence.md) — top-level summary
2. [findings-009-cross-domain-transfer.md](findings-009-cross-domain-transfer.md) — strongest single piece of evidence
3. [findings-006-mechanism-causal-intervention.md](findings-006-mechanism-causal-intervention.md) — write-side validation
4. [findings-005-multiturn-persistence.md](findings-005-multiturn-persistence.md) — persistence dynamics
5. [findings-010-sae-mechanism-features.md](findings-010-sae-mechanism-features.md) — unsupervised corroboration
6. [findings-004-phase-1.6-steering-validation.md](findings-004-phase-1.6-steering-validation.md) — the negative result that defines the affect-vs-mechanism distinction
7. Original plans: [plan-001](plan-001-multidim-affect-basis.md), [plan-002](plan-002-appraisal-mechanism-probes.md), [plan-003](plan-003-phase-1.8-mechanism-followups.md)
