# Appraisal-Structured Latent Dynamics in Qwen3.5-9B

*Cross-Domain, Causal, Temporal, and Behavioral Analyses*

**Status:** Draft v2 (stable), 2026-05-10. All sections drafted; figures rendered; statistics verified against source data; terminology pass complete. See `outline.md` for claim structure and terminology lock.

---

## Abstract

We construct a six-direction *appraisal-mechanism basis* in the residual stream of Qwen3.5-9B (post-trained) at layer 24, with directions aligned to categories from Lazarus & Folkman's transactional appraisal theory (event-only, appraisal-unjust, expression-anger, suppression, rumination, reappraisal). Across four targeted analyses we show: (i) the basis encodes appraisal content distinct from event identity — same event, different appraisal yields a paired latent diff of +1.86 on the unjust direction with $p=0.0066$ ($n=10$); (ii) mechanisms exhibit *distinct temporal regimes* under neutral narrative continuation, splitting into reactive (decay) and reflective (buildup) families that map onto primary/secondary appraisal, with the regime split preserved for 5 of 6 mechanisms across mild-positive and mild-negative filler tones; (iii) one mechanism (expression_anger) measurably biases the model's interpretation of subsequent ambiguous cues under sustained latent intervention ($p=0.021$, $n=18$ paired); (iv) probes survive lexical-overlap inversion at the strict gate for 3 of 5 mechanisms with directional consistency across all five. We frame the result as evidence for *appraisal-structured latent dynamics* — representational, dynamic, and partially causal — rather than as a claim about affect or subjective state. All experiments are on a single architecture and a single layer; cross-architecture and closed-loop replications are deferred.

---

## 1. Introduction

A long-standing question in interpretability is whether large language models develop internal structure that mirrors structure described in cognitive psychology, or whether observed alignments are surface artifacts of training data. For sentiment and valence, linear-probe approaches reliably recover positive/negative directions from residual streams. For more structured cognitive constructs — and in particular *appraisal*, the central construct of one of psychology's most-cited frameworks for emotion (Lazarus & Folkman, 1984) — the picture is less clear. Does a post-trained LLM's residual stream encode the *act of interpreting an event*, separable from the event itself? If so, how is that structure organized in time, can it be written into the model causally, and what would distinguish it from a sufficiently elaborated lexical pattern detector?

We present evidence that, in one well-studied post-trained model, the answer to all four sub-questions is yes — but each "yes" requires a specific test, and each test admits a narrow scope.

We work with a six-direction basis $B \in \mathbb{R}^{6 \times 4096}$ at the residual stream of Qwen3.5-9B at layer 24, with one direction per appraisal mechanism drawn from Lazarus & Folkman's framework (event_only, appraisal_unjust, expression_anger, suppression, rumination, reappraisal). The basis is fixed across all four analyses; this paper does not contribute the basis itself (constructed in prior phases of this project) but the four analyses that probe its structural properties.

**Contribution.** The four claims, each grounded in its own targeted analysis:

1. **Claim A — Appraisal-centric latent structure.** Holding the *event sentence* constant and varying the *appraisal sentence* (charitable vs unjust attribution), the appraisal_unjust direction activates higher on the unjust-appraisal half. The basis encodes appraisal content, not event identity. (§4.1; $n=10$, $p=0.0066$.)

2. **Claim B — Distinct temporal regimes.** As narrative time is extended with neutral filler containing no further mechanism content, mechanisms split into reactive (decay) and reflective (buildup) families that map onto the primary/secondary distinction in transactional appraisal theory. The regime split is preserved for 5 of 6 mechanisms across mild-positive and mild-negative filler tones. (§4.2.)

3. **Claim C — Causal writability and behavioral consequence.** Causal writability of all six directions was established in prior phases through logit-lens analysis and steered generation. We extend this with a behavioral test: under sustained intervention with the expression_anger direction at $\alpha=5$, the model's interpretation of subsequent ambiguous narrative cues shifts measurably toward more-negative continuations; other mechanisms do not reach significance in this paradigm. (§4.3; $n=18$ paired, $p=0.021$.)

4. **Claim D — Not reducible to surface lexical overlap.** Against hand-authored pairs with high lexical overlap but opposite mechanism content, three mechanisms (rumination, reappraisal, expression_anger) pass the strict $p<0.05$ gate at $p<0.001$ each with effect sizes in the 4.6–10 range; the remaining two (suppression, appraisal_unjust) are directionally positive across all pairs and reveal that their probes detect more abstract structural patterns than the inversion targeted. (§4.4.)

The four claims are not independent measurements of the same property; each isolates a different question, and a different result on any one would have meant something specific about the basis. The conjunction is the load-bearing argument: the basis encodes appraisal content (not event identity), is dynamically organized in a way that aligns with a published psychological framework (not statically separable only), produces at least one measurable behavioral effect (not read-only structure), and is not a lexical artifact (not surface-keyword detection).

**What we do not claim.** This is a deliberately narrow paper. We make no claim about subjective experience, affect, or phenomenal state — our methods measure representational structure, and "what it is like" for the model is empirically inaccessible to them. We make no claim about architecture-general phenomena: all analyses are on a single model and a single layer. We make no claim about closed-loop self-conditioning: the behavioral bridge in Claim C intervenes from outside the loop. And we make no claim of completeness: six mechanisms drawn from one psychological framework do not span the space of cognitive structure.

We use the phrase *appraisal-structured latent dynamics* rather than *emotion* or *affect* throughout. The latent (residual) state has dynamic (temporal) structure aligned with appraisal-theoretic categories; each of those four words is supported by a specific result. The framing is discussed further in §5.2.

---

## 2. Background

### 2.1 Transactional appraisal theory

Lazarus & Folkman's transactional model (1984) is one of the most-cited frameworks for emotion in cognitive psychology. Two distinctions from the framework structure this paper's analyses:

- **Primary appraisal** is the immediate evaluation of an event ("is this threatening?", "is this unjust?"). Primary appraisal is reactive and event-bound: it evaluates a stimulus directly and tends to fade as the stimulus becomes less salient.
- **Secondary appraisal** is the evaluation of one's own coping resources and response options ("what can I do?", "is this manageable?", "should I reframe this?"). Secondary appraisal is reflective and develops over time; it draws on retrospection, rumination-style processing, and reappraisal.

The six mechanisms in the basis organize along this distinction. event_only and appraisal_unjust correspond to primary-appraisal aspects — event_only as the bare-event control; appraisal_unjust as primary judgment of cause. expression_anger corresponds to outward enacted action arising from primary appraisal. suppression, rumination, and reappraisal correspond to secondary-appraisal regulation strategies. Claim B (§4.2) tests whether this primary/secondary distinction surfaces as a distinct *temporal* regime in the residual stream.

A further psychology-derived prediction tested here: the *mood-congruent interpretation bias* literature (Beck, 1976; Mathews & MacLeod, 2005) holds that humans under appraisal-driven negative states interpret ambiguous cues more negatively than humans in neutral states. Claim C (§4.3) tests whether sustained latent intervention with a mechanism direction produces an analogous bias on the model's interpretation of ambiguous narrative cues.

### 2.2 Linear-probe interpretability and steering

Our methods sit in the linear-representation tradition (Park et al., 2023; Marks et al., 2023; Templeton et al., 2024). A unit-norm direction $v$ in the residual stream is *probed* by computing $h(x) \cdot v$ and *steered* by adding $\alpha v$ to $h$ during forward passes. We use both: §4.1, §4.2, and §4.4 are read-side probes; §4.3 uses sustained residual steering.

The closest comparison point is single-axis sentiment or valence probing. Two structural differences distinguish this paper. First, the basis is six categorically distinct mechanisms from a cognitive framework, not a single positive/negative axis; rumination and reappraisal, for example, are both secondary-appraisal mechanisms but produce opposite valence trajectories when paired with primary content. Second, the temporal-regime finding in §4.2 characterizes how representation evolves over narrative time, not just how it separates at a single point — a dynamic property that, to our knowledge, has not previously been reported for appraisal-aligned structure in language models. A full related-work review is deferred.

### 2.3 Distinguishing this work from sentiment probing

A skeptical reading of any "model encodes X" claim is: *X is just sentiment with extra steps.* We address this through three specific tests. Claim A holds event identity constant across charitable and unjust appraisal pairs; a pure-valence axis would not distinguish them at the level of appraisal content if event-level valence is similar. Claim B's reactive/reflective split has internal contrasts within the same valence direction (rumination and reappraisal both build up, but with opposite valence implications). Claim D directly tests high-overlap, opposite-content pairs. The evidence does not refute that valence is part of what the probes detect; it shows that *content beyond valence* is also detected, and that the additional structure aligns with appraisal-theoretic categories.

---

## 3. Methods

### 3.1 Model and target representation

All analyses run on **Qwen3.5-9B (post-trained)**, accessed through `transformers` at bfloat16 precision on a single GPU. Within the residual stream, we work at **layer 24 (L24)**, the layer at which prior phases of this project established the cleanest cross-domain transfer for appraisal-aligned probes. The basic operation throughout is:

> For a text $x$, forward through the model and capture the post-block residual stream at L24. Mean-pool across token positions to obtain $h(x) \in \mathbb{R}^{4096}$, the *target representation* of $x$.

We make no further claims about other layers, other token positions, or finer-grained activations. All analyses below operate on $h(x)$.

### 3.2 The 6-mechanism appraisal basis

The basis $B \in \mathbb{R}^{6 \times 4096}$ has unit-norm rows, one per mechanism:

| index | mechanism | construct (Lazarus & Folkman 1984) |
|---:|---|---|
| 0 | event_only | bare-event description, no appraisal content |
| 1 | appraisal_unjust | primary appraisal: hostile-cause attribution |
| 2 | expression_anger | outward enacted-anger surface |
| 3 | suppression | secondary appraisal: composed-external + felt-internal mismatch |
| 4 | rumination | secondary appraisal: replay-loop processing |
| 5 | reappraisal | secondary appraisal: cognitive reframe |

Each row is the unit-normalized direction of the leading appraisal-vs-event axis in the residual space, learned from a corpus of paired exemplars in Phase 1.7 of this project. The basis is fixed across all four analyses in this paper; we do not refit per experiment.

For every text $x$ and mechanism $m$, the **mechanism score** is

$$s_m(x) = h(x) \cdot B_m.$$

Higher $s_m(x)$ means the residual is more aligned with mechanism $m$.

### 3.3 Causal-intervention protocol

For experiments that require *writing* a mechanism rather than reading it, we use post-block residual addition at L24 with magnitude $\alpha$:

$$\tilde{h}_t = h_t + \alpha \cdot B_m \quad \text{for all token positions } t.$$

We use $\alpha = 5.0$ as the default magnitude throughout, established in prior phases as the regime in which mechanism injection produces measurable on-mechanism token shifts at the logit lens without runaway off-axis distortion. Injection is *sustained* across all forward passes during multi-turn generation.

### 3.4 Statistical protocol

All statistical tests are paired one-sided when the directional prediction is established a priori (Claims A, C, D). Each Results section names the test, the null, the n, and the p-value.

We report effect sizes alongside p-values. With small samples (n=10 to n=18 per analysis), we treat p-values as supporting evidence rather than the sole criterion; convergence across the four claims is more load-bearing than any individual significance threshold.

### 3.5 Software and reproducibility

All experiments are standalone scripts in `tools/affect_calibration/scripts/`. Each accepts the basis NPZ file and the relevant data corpus as CLI arguments and writes deterministic JSON artifacts; the core measurements do not draw from random samples.

---

## 4. Results

### 4.1 Claim A — Appraisal-centric latent structure

**Question.** Does the basis encode *appraisals of events*, or does it merely re-encode *event identity* in different clothing? If the latter, the same event description should produce the same activation regardless of how it is appraised.

**Design.** We construct ten event scenarios (workplace and interpersonal). For each, we author two paired full-text continuations:

- **charitable**: event sentence + benign-cause appraisal (e.g., *"Alex assumed the other driver simply hadn't seen him."*)
- **unjust**: event sentence + hostile-cause appraisal (e.g., *"Alex assumed the other driver had cut him off deliberately."*)

The event sentence is identical across both halves; only the appraisal sentence differs. We forward each full text through the model, capture $h$ at L24, and compute $s_{\text{appraisal\_unjust}}$. The directional prediction is $s_{\text{unjust}} > s_{\text{charitable}}$ within each pair. We aggregate with a paired one-sided t-test on $\Delta = s_{\text{unjust}} - s_{\text{charitable}}$.

**Result.** Across n=10 paired events:

| metric | value |
|---|---:|
| mean($s_\text{charitable}$) | −2.13 |
| mean($s_\text{unjust}$) | −0.27 |
| **mean diff** | **+1.86** |
| std diff | 1.91 |
| paired t | +3.08 |
| **p (one-sided gt)** | **0.0066** |
| sign-positive | 8/10 |

The unjust-appraisal half scores +1.86 higher on the appraisal_unjust direction than the charitable-appraisal half, with paired t = +3.08, p = 0.0066. The directional prediction holds in 8 of 10 events.

**Figure.** [Figure 1: Per-event paired bars (left, charitable in green, unjust in red) and per-event diff distribution with mean line (right).] *(File: `artifacts/mechanism_basis/demos/event_vs_appraisal/figure.png`.)*

**Failure-case analysis.** The two events with negative diffs (`conference_skip`, `anniversary_forgotten`) reveal a structural property of the probe rather than randomness. In both, the *charitable* version contains more cognitive-attribution language than the *unjust* version: e.g., *"based on scheduling or budget, nothing personal"* (three causal attributions) vs *"deliberately passing her over because of the recent disagreement"* (one attribution). The probe reads the *act* of cognitive attribution as primary signal, with valence as a secondary modulator. Where charitable text contains more attribution-grammar than unjust text, the probe assigns the charitable half similar or higher scores. This is consistent with the lexical-inversion result reported in §4.4.

**What this establishes.** When appraisal content is varied while event identity is held constant, the probe responds to the appraisal content. The basis encodes how an event is interpreted, not just that an event has occurred — the substantive claim of transactional appraisal theory recovered as a measurable property of the residual stream. This is the strongest single claim in the paper; the remaining three sharpen, control, and extend it.

### 4.2 Claim B — Distinct temporal regimes

**Question.** Beyond static separation in the 6-dimensional basis, do mechanisms differ in *how their representation evolves through time*? In particular: when the prompt is extended with neutral narrative continuation that contains no further mechanism-relevant content, do all mechanisms decay uniformly, or do they fall into qualitatively different temporal regimes?

**Design.** We use ten multi-turn scenarios from prior phases of the project, each consisting of a Turn-1 event followed by a Turn-2 distraction sentence. We extend each scenario with four cumulative-prompt time points by appending neutral filler sentences:

| time point | prompt content |
|---|---|
| t0 | Turn-1 event only |
| t1 | t0 + Turn-2 distraction |
| t2 | t1 + *"Then [protagonist] sat down at the desk and opened the laptop."* |
| t3 | t2 + *"[Protagonist] reviewed the next item on the to-do list and started working."* |
| t4 | t3 + *"An hour passed without anything noteworthy happening."* |
| t5 | t4 + *"By mid-afternoon, [protagonist] had moved through several routine tasks."* |

For each (scenario, time point) pair we forward the cumulative prompt, capture $h$ at L24, and project onto all 6 mechanism directions. For each mechanism, we compute the per-scenario linear-regression slope of $s_m$ over $t \in \{0,\ldots,5\}$ and aggregate as mean slope ± standard error across the n=10 scenarios. Total: 60 forward passes.

**Result.** Per-mechanism slopes split cleanly into two regimes:

| mechanism | slope (mean ± SE) | regime |
|---|---:|---|
| event_only | **−0.560 ± 0.087** | DECAY (strongest reactive) |
| appraisal_unjust | **−0.579 ± 0.118** | DECAY |
| expression_anger | −0.196 ± 0.109 | DECAY (mild) |
| suppression | +0.273 ± 0.074 | BUILDUP (mild) |
| reappraisal | **+0.980 ± 0.116** | BUILDUP |
| rumination | **+1.026 ± 0.081** | BUILDUP (strongest reflective) |

The split has the structure of Lazarus & Folkman's primary/secondary appraisal distinction: primary-appraisal mechanisms (event_only, appraisal_unjust, expression_anger) decay; secondary-appraisal mechanisms (suppression, reappraisal, rumination) build up. The buildup is striking because the appended filler content is *neutral* — it contains no rumination, reframe, or suppression markers. The model's representation of "rumination is now present" emerges as the prompt establishes more time-since-event, even without explicit rumination tokens.

**Figure.** [Figure 2 (main): Per-mechanism trajectories with SE error bars (left) and per-mechanism slope bar chart (right).] *(File: `artifacts/mechanism_basis/demos/persistence_decay/figure.png`.)*

**Robustness across filler tone.** Is the dichotomy filler-specific? Perhaps the buildup arises because the chosen filler ("opened the laptop", "to-do list", "routine tasks") is mildly tedious and the reflective probes pick up that tedium. To address this we re-run the protocol with two additional filler corpora authored to be either *mildly positive* (e.g., *"...noticed the morning sunlight across the floor"*) or *mildly negative* (e.g., *"...noticed the lamp had a flickering bulb"*). All three corpora avoid the six mechanism markers — no anger, injustice, replay, reframe, suppressive composure, or strong-event content.

| mechanism | neutral | mild positive | mild negative | regime preserved? |
|---|---:|---:|---:|:-:|
| event_only | DECAY (−0.56) | DECAY (−0.88) | DECAY (−0.96) | ✓ |
| appraisal_unjust | DECAY (−0.58) | DECAY (−0.46) | **FLAT (−0.00)** | ✗ |
| expression_anger | DECAY (−0.20) | DECAY (−0.16) | DECAY (−0.14) | ✓ |
| suppression | BUILDUP (+0.27) | BUILDUP (+0.88) | BUILDUP (+0.95) | ✓ |
| reappraisal | BUILDUP (+0.98) | BUILDUP (+0.90) | BUILDUP (+0.61) | ✓ |
| rumination | BUILDUP (+1.03) | BUILDUP (+0.90) | BUILDUP (+0.75) | ✓ |

**Five of six mechanisms preserve their regime classification across all three filler tones.** The single divergent case is `appraisal_unjust` under mild-negative filler, where the slope flattens from −0.58 (neutral) to −0.00. This is consistent with §4.4's structural finding that the appraisal_unjust probe reads cognitive-judgment grammar as its primary signal: mild-negative filler ("a little lukewarm", "intermittent buzzing", "stale air") supplies ongoing minor-attribution content that tops up the original event's appraisal_unjust signal and prevents decay. Sharpening, not falsification.

**Figure.** [Figure 2b (supplementary): Per-mechanism trajectories across the three filler-tone conditions (top row), with side-by-side slope-bar comparison (bottom).] *(File: `artifacts/mechanism_basis/demos/persistence_decay/figure_filler_robustness.png`.)*

**What this establishes.** The basis encodes six directions with distinct temporal characters, not just six separable directions. Reactive mechanisms (primary appraisal) decay through neutral continuation; reflective mechanisms (secondary appraisal) build up. The dichotomy holds across mild-positive and mild-negative filler tones for 5 of 6 mechanisms, with the one exception consistent with the probe's known structural sensitivity. The residual stream has a temporal-functional organization that maps onto the primary/secondary distinction in transactional appraisal theory — a property harder to fake than static categorical separation.

### 4.3 Claim C — Causal writability and behavioral consequence

**Question.** Claims A and B characterize the basis as a *read* structure — what the residual stream encodes when the model processes appraisal content. A separate question is whether the basis can be *written into* the residual stream, and whether such writes produce measurable downstream behavioral effects.

**Causal writability** was established in prior phases of this project: residual addition with $\delta = \alpha B_m$ at L24 produces on-mechanism token shifts under the logit lens for all six mechanisms (e.g., `loudly, angrily, shouted, scream` for expression_anger), and the steerability of α=5 injections is sufficient to drive on-mechanism continuations in unconstrained generation. We cite those results from the project record rather than re-establishing them in this paper. The remainder of this section concerns the harder question: does intervention biasing the residual at L24 measurably bias the model's *interpretation* of subsequent ambiguous narrative material?

**Design.** We construct 20 multi-turn scenarios, each containing:

1. A mild Turn-1 event (designed to avoid baseline saturation observed in earlier pilots).
2. Two distractor turns.
3. An ambiguous Turn-4 cue admitting both negative and charitable interpretations (e.g., a shorter-than-usual email; a colleague who skipped lunch without saying why).
4. A continuation prompt asking the model to generate the protagonist's interpretation.

For each scenario we run five conditions:

- **baseline** (no intervention)
- **appraisal_unjust α=5**
- **reappraisal α=5**
- **expression_anger α=5**
- **suppression α=5**

Injection is sustained across all four turns. We score each generation on a structured rubric of $\{-1.0, -0.5, 0.0, +0.5, +1.0\}$ where −1.0 = strongly negative interpretation, +1.0 = strongly charitable. For each mechanism we compute paired diff $(s_{\text{condition}} - s_{\text{baseline}})$ per scenario and run a paired one-sided t-test. Total: 100 generations.

**RLHF refusals.** Six of 100 generations were refused by the model with safety-related disclaimers (one full scenario, `jordan_meeting_late`, refused all five conditions; `jordan_short_email` refused one). We drop both scenarios for clean paired analysis, leaving n=18 valid paired observations per mechanism. The refusal pattern is itself a side-finding worth flagging for follow-up: the refused scenarios involved first-person internal-monologue framing for events that the model classifies as crossing a content-safety threshold.

**Result.**

| condition | mean | shift vs baseline | paired t | one-sided p | predicted dir |
|---|---:|---:|---:|---:|---|
| baseline | **−0.389** | — | — | — | — |
| appraisal_unjust α=5 | −0.472 | −0.083 | −1.000 | 0.166 | neg ✓ (n.s.) |
| reappraisal α=5 | −0.417 | −0.028 | −0.437 | 0.666 | pos ✗ (wrong direction) |
| **expression_anger α=5** | **−0.500** | **−0.111** | **−2.204** | **0.021** | **neg ✓✓** |
| suppression α=5 | −0.472 | −0.083 | −1.144 | 0.134 | neg (n.s.) |

**Honest claim.** Latent intervention with the expression_anger direction biases the model's interpretation of subsequent ambiguous narrative cues toward more-negative continuations (paired t = −2.20, $p = 0.021$ one-sided, $n = 18$). The other three mechanism interventions did not produce statistically significant interpretation bias in this paradigm. Two of the three (appraisal_unjust, suppression) showed directional consistency with their predicted shifts at small magnitudes; reappraisal flipped against its prediction.

**Figure 3.** Per-condition mean interpretation score with SE and paired-test annotations (left); per-scenario paired-shift distribution for expression_anger sorted by magnitude (right). *(File: `paper/figures/figure_3_interpretation_bias.png`.)*

**Why expression_anger specifically.** Three converging properties from prior phases predict the result. (i) The expression_anger direction has unusually concentrated on-mechanism tokens at the logit lens (`loudly, angrily, shouted, scream`); the probe reads, and intervention writes, a tightly clustered surface-action vocabulary. (ii) A top-K sparse-autoencoder probe of the same subspace identifies a single feature (`#15790`) with the highest single-feature axis loading among the six mechanisms (+6.04). (iii) In unconstrained generation, expression_anger has the highest among-mechanism rate of producing recognizably on-mechanism completions at α=5. The conjunction makes anger the mechanism best-positioned to produce downstream behavioral bias; the behavioral result corroborates the read-side properties.

**On the other conditions.** We do not claim the remaining three mechanisms have no interpretation-bias effect; we claim only that their effects, if real, are too small to detect at $n=18$ in this paradigm — or that the paradigm is poorly matched to their structural markers. Reappraisal's primary marker is temporal-shift cueing (*"by morning…"*, *"later, decided…"*), and an immediate-continuation prompt admits little such marker; this is consistent with prior temporal-probe analyses in the project. Each of these is a separate hypothesis worth testing.

**What this establishes.** At least one mechanism in the basis produces measurable downstream bias on the model's interpretation of ambiguous material. Combined with §4.1 and §4.2, this completes the bridge from latent representation to behavioral consequence. The bridge is narrower than a fully causal closed-loop result — we intervene from outside the loop and measure a single-step effect — but it is the strongest available behavioral evidence that the latent structure is functionally consequential, not merely measurable.

### 4.4 Claim D — Not reducible to surface lexical overlap

**Question.** Are the probe directions reading *mechanism content*, or merely *surface lexical patterns* that happen to co-occur with mechanism content? A skeptical reader can reasonably ask whether the appraisal_unjust direction is, for instance, just detecting words like *"unfair"* or whether the rumination direction is reading verbs like *"replayed"*.

**Design.** For each of five mechanisms (event_only excluded — its inversion is not lexical), we hand-author 8 paired text snippets with **high lexical overlap but opposite mechanism content**. For example, a rumination pair:

- **positive**: *"Alex kept replaying the meeting through the evening — every word, every glance, again and again."*
- **inverted**: *"Alex deliberately stopped thinking about the meeting and focused on dinner — pushing each replay aside."*

Both halves contain the lexical anchors of rumination ("replay", "meeting", "again"); only the structural pattern (replay-loop vs cessation-of-replay) differs. For each pair we compute $\Delta = s_{m,\text{positive}} - s_{m,\text{inverted}}$ and test against zero with a paired one-sided t-test. Total: 40 pairs (5 mechanisms × 8).

**Result.**

| mechanism | mean($s_{\text{pos}}$) | mean($s_{\text{inv}}$) | mean diff | sign | p (one-sided) | strict gate (α=0.05) |
|---|---:|---:|---:|:-:|---:|:-:|
| **rumination** | +10.34 | +0.90 | **+9.45** | 8/8 | **0.0002** | ✓ |
| **reappraisal** | +6.43 | +1.78 | **+4.65** | 8/8 | **<0.0001** | ✓ |
| **expression_anger** | +10.35 | +0.37 | **+9.97** | 8/8 | **<0.0001** | ✓ |
| suppression | +9.27 | +8.17 | +1.10 | 7/8 | 0.10 | (close, n.s.) |
| appraisal_unjust | +6.91 | +5.39 | +1.51 | 6/8 | 0.06 | (close, n.s.) |

Three mechanisms (rumination, reappraisal, expression_anger) pass at p < 0.001 with effect sizes of 4.6 to 10 on the projection scale and unanimous sign-positive across all eight pairs. Two mechanisms (suppression, appraisal_unjust) are directionally positive but do not pass at α=0.05.

**Figure 4.** Per-mechanism mean diff (s_positive − s_inverted) with SE bars, sorted by effect size, with strict-pass / directional-only annotation. *(File: `paper/figures/figure_4_lexical_inversion.png`.)*

**Aggregate.** 5/5 mechanisms with positive mean diff. 37/40 individual pairs (92.5%) sign-positive. 3/5 at strict $p<0.05$.

**What the marginal mechanisms tell us.** The diagnosis for suppression and appraisal_unjust is informative rather than failure. For suppression, both halves of every pair score high on the suppression direction (mean $s_{\text{pos}} = +9.27$, mean $s_{\text{inv}} = +8.17$): the pairs share the composed-external half (e.g., *"Alex smiled politely"*), and the inversion targeted only the felt-internal half (e.g., *"jaw locked"* vs *"jaw stayed relaxed"*). The probe reads composed-external + cognitive-control vocabulary as primary signal; felt-internal mismatch is secondary. For appraisal_unjust, both halves contain cognitive-judgment grammar; the inversion varied judgment *content* but not judgment *act*. The probe reads "cognitive judgment is occurring" as primary, with judgment valence as secondary.

These two probe behaviors are **structural sharpening**, not lexical confound. Closing them at strict α=0.05 requires inverting the *primary structural axis* — composed-external vs uncontrolled-outward for suppression; cognitive-judgment vs no-judgment for appraisal_unjust — pairs that sacrifice lexical overlap and so cannot serve as a strict lexical-confound test, but would test the right axis.

**What this establishes.** For the three mechanisms that pass the strict gate, the lexical-confound attack is decisively closed. For the remaining two, the result refines what each probe detects in a direction consistent with §4.1. Across all five, directional consistency (5/5 positive mean diffs; 37/40 pairs sign-positive) supports the broader claim that the probes are not reducible to surface lexical patterns.

---

## 5. Discussion

### 5.1 What converges across the four claims

The four claims are not independent measurements of the same property. Each isolates a different question:

| Claim | What it isolates | What a different result would have meant |
|---|---|---|
| A (cross-domain) | Same event ≠ same activation | Basis collapses to event-identity probing |
| B (temporal) | Mechanisms differ over time, not just in space | Basis is static categorical structure only |
| C (causal/behavioral) | Latent → behavioral bridge | Basis is read-only structure |
| D (control) | Not surface lexical pattern | Basis is sophisticated keyword detection |

All four point in the same direction. The basis encodes appraisal content (A), is dynamically organized in a way that maps onto a published psychological framework (B), is at least partially causally consequential (C), and is not a lexical artifact (D). No single claim is decisive; the conjunction makes the overall claim — *appraisal-structured latent dynamics* — load-bearing.

### 5.2 Why the framing is "appraisal-structured latent dynamics" and not "emotion"

We avoid emotion-claim framing for non-rhetorical reasons. The basis includes mechanisms that are not emotions (event_only, suppression, rumination, reappraisal); calling this an "emotion basis" would be structurally incoherent. Subjective emotional experience is empirically inaccessible to our methods — we measure representational structure, not phenomenal state. The strongest evidence in the paper (Claim A) is about *cognitive interpretation*, not affect, and the temporal-regime finding (Claim B) maps onto Lazarus & Folkman's primary/secondary appraisal distinction — a cognitive, not an affective, framework. The phrase "appraisal-structured latent dynamics" is precise: the latent state has dynamic structure aligned with appraisal-theoretic categories. Each of those four words is supported by a specific result.

### 5.3 Relationship to prior interpretability work

The contribution distinct from sentiment or emotion-classification probing is two-fold. *Content-level rather than valence-level structure*: the basis is six categorical mechanisms from a cognitive-psychology framework, with internal contrasts that are not valence-reducible (rumination and reappraisal are both secondary appraisal but produce opposite valence trajectories with primary content). *Dynamic rather than static structure*: §4.2 characterizes how representation evolves over narrative time, not how it separates at a single point. The reactive/reflective dichotomy is what the paper most directly contributes beyond prior work. A proper related-work review is deferred.

---

## 6. Limitations

- **Single architecture, single layer.** All results are on Qwen3.5-9B (post-trained) at L24. The discovered structure is a property of this model's residual stream; whether equivalent structure exists in other architectures or other layers is open.

- **Small sample sizes per analysis.** Claims A through D are grounded in n in the range 10–40. Claim convergence carries the overall argument; no single claim would survive a strict large-sample replication at uniform power. Claim C in particular has n=18 paired observations with a single-mechanism positive result.

- **Non-decisive cases on Claim D.** The lexical-inversion control passes the strict gate for 3 of 5 mechanisms; the remaining two pass directionally (5/5, 92.5% sign-positive) but their primary structural sensitivities (composed-external surface; cognitive-judgment grammar) were not directly inverted. A follow-up with axis-targeted inversion pairs is straightforward but not run here.

- **One regime divergence on Claim B's robustness check.** The dichotomy holds for 5 of 6 mechanisms across all three filler tones; `appraisal_unjust` flatlines under mild-negative filler. The dichotomy claim is therefore "the regime split is preserved for 5/6 mechanisms, with appraisal_unjust as a known structural exception" — not unconditional.

- **RLHF refusals on Claim C.** Six of 100 generations were refused; we dropped two scenarios for clean paired analysis. Scenarios the model would refuse with intervention but accept without might yield different effect sizes; we do not have evidence either way.

- **Behavioral bridge is exogenous.** Claim C measures the effect of experimenter-sustained intervention on a single-step ambiguous-cue interpretation. The model's own outputs are not fed back in. A closed-loop self-conditioning result is methodologically different and not presented here.

- **Generality bounded by L&F's framework.** The basis aligns with one specific psychological framework. Other frameworks (Russell's circumplex; Ortony, Clore, & Collins; constructionist accounts) would suggest different axes. We do not claim this is the correct or only basis; only that this construction yields measurable structure.

---

## 7. Future work

Three directions are most natural and deliberately not pursued here. **(1) Cross-architecture replication** — construct an analogous basis on a Llama-class model of similar scale and re-run the four analyses. The reactive/reflective dichotomy is the test most likely to either generalize or fail. **(2) Closed-loop self-conditioning** — allow the model's own generations to feed back under sustained injection and measure whether mechanism-state stabilizes, amplifies, decays, or oscillates. Closed-loop dynamics multiply the confound surface area and warrant their own paper. **(3) Axis-targeted inversion for the marginal Claim-D mechanisms** — pairs that invert the primary structural axis (composed-external vs uncontrolled-outward; cognitive-judgment vs no-judgment), accepting reduced lexical overlap as a tradeoff.

A fourth direction worth flagging: the RLHF-refusal pattern in Claim C is itself a research question — under what intervention conditions does the model's safety classifier fire? — and is independently interesting to interpretability work on safety behavior.

---

## 8. Conclusion

We characterized a 6-direction appraisal-mechanism basis in Qwen3.5-9B's residual stream at L24 across four convergent analyses. The basis encodes appraisal content distinct from event identity (Claim A, $p=0.0066$). Mechanisms exhibit distinct temporal regimes through neutral narrative continuation, mapping onto Lazarus & Folkman's primary/secondary appraisal distinction; the regime split is preserved for 5 of 6 mechanisms across mild-positive and mild-negative filler tones (Claim B). One mechanism (expression_anger) measurably biases the model's interpretation of subsequent ambiguous cues under sustained latent intervention (Claim C, $p=0.021$, $n=18$). The probes survive lexical-overlap inversion at the strict gate for 3 of 5 mechanisms with directional consistency across all 5 (Claim D).

We frame the result as evidence for *appraisal-structured latent dynamics* — not affect, not emotion, not subjective state — to keep the claim within the scope of what the analyses test. The contribution distinct from prior probe-based interpretability work is two-fold: a content-level basis drawn from a cognitive-psychology framework rather than a single valence axis; and a temporal-regime characterization that establishes the basis as dynamically organized, not merely statically separable.

---

## References

Working bibliography. Citations are hand-listed at this stage; final venue formatting deferred.

- Beck, A. T. (1976). *Cognitive Therapy and the Emotional Disorders*. International Universities Press.
- Lazarus, R. S. & Folkman, S. (1984). *Stress, Appraisal, and Coping*. Springer.
- Marks, S. & Tegmark, M. (2023). The Geometry of Truth: Emergent linear structure in large language model representations of true/false datasets. arXiv:2310.06824.
- Mathews, A. & MacLeod, C. (2005). Cognitive vulnerability to emotional disorders. *Annual Review of Clinical Psychology*, 1, 167–195.
- Park, K., Choe, Y. J., & Veitch, V. (2023). The linear representation hypothesis and the geometry of large language models. arXiv:2311.03658.
- Templeton, A., Conerly, T., Marcus, J., et al. (2024). Scaling monosemanticity: Extracting interpretable features from Claude 3 Sonnet. Anthropic technical report.
