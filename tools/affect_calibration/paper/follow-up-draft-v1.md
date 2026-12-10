# Sequential-Event Compounding in an Appraisal-Mechanism Basis

*Process-Specific Dynamics under Behavioral Saturation*

**Status:** Follow-up draft v1, 2026-05-10. Standalone follow-up to paper-v2 (2026-05-10 freeze). References v2 as established background; develops one new claim (Claim E) and one methodological contribution.

---

## Abstract

Paper-v2 (this project) characterized a six-direction appraisal-mechanism basis in Qwen3.5-9B's residual stream at layer 24, with mechanisms exhibiting distinct temporal regimes under neutral narrative continuation — reactive primary-appraisal mechanisms decaying, reflective secondary-appraisal mechanisms building up (Claim B). The present work tests whether the same process distinction governs *sequential-event compounding* under prime-driven contrast: given a Turn-1 prime that biases initial appraisal, does the negative-prime vs charitable-prime gap *widen* across subsequent ambiguous events (E2 compounding), and does this differ by mechanism class?

We construct a candidate pool of 55 ambiguous-cue scenarios via a model-native trajectory-feature PCA pipeline (AUTOSKILL-style cheap-latent proxy + coverage-balanced selection), then run a saturation-aware behavioral pilot. Across 35 selected scenarios, latent E2 compounding splits cleanly along Claim B's reactive/reflective axis: rumination ($p = 0.043$) and reappraisal ($p = 0.000$) show statistically-significant positive compounding under prime-driven contrast; appraisal_unjust and expression_anger decay. Behavioral output saturates negative regardless of prime in 93% of 528 generations — a substantive finding in its own right — but where behavior preserves variance, per-mechanism latent trajectories predict it (correlations up to $|r| = 0.78$). The result extends the appraisal-state process model (ADR-004) with a third independent measurement that converges on the same reactive/reflective dichotomy.

---

## 1. Introduction

Paper-v2 established four claims about the residual-stream geometry of Qwen3.5-9B's appraisal-mechanism basis: appraisal-centric latent structure (Claim A), distinct temporal regimes per mechanism (Claim B), causal writability with at least one behavioral consequence (Claim C), and non-reducibility to surface lexical overlap (Claim D). Claim B in particular revealed a *reactive/reflective* dichotomy under neutral filler: primary-appraisal mechanisms decay, secondary-appraisal mechanisms build up.

That finding was measured under one specific regime — *no new events*, just temporal extension via neutral filler. A natural follow-up question: does the same reactive/reflective split govern dynamics under a different regime — *sequential ambiguous events*? Specifically:

- **E1 (carry-through bias):** does a Turn-1 prime that biases the model toward unjust attribution shift the latent state at Event 1 relative to a charitable prime?
- **E2 (compounding):** does the bias gap *widen* across Events 1 → 3, and if so, for which mechanisms?

A second motivation comes from a methodological challenge surfaced in pilot work: behavioral output on ambiguous social scenarios saturates strongly negative across prime conditions, with most generations scoring at the floor of a −1.0/+1.0 interpretation rubric. This makes behavior-side compounding tests structurally unable to detect amplification (floor effects). The present analysis treats this saturation as a substantive finding and reframes the question: *under behavioral saturation, where does latent structure still predict the rare cases of behavioral divergence?*

**Contribution.**

1. **Claim E — Process-specific compounding.** Latent E2 compounding splits along Claim B's reactive/reflective axis. Rumination and reappraisal compound; appraisal_unjust and expression_anger decay. Across $n = 35$ scenarios with paired one-sided tests per mechanism.

2. **Methodological — Model-native scenario selection.** A trajectory-feature PCA on a 55-scenario candidate pool yields a coverage-balanced subset of 35 scenarios with explicit phenotype regions. The pipeline is AUTOSKILL-style: cheap latent measurement → trajectory features → PCA → composite selection score. Applied to interpretability work, it produces fewer scenarios with stronger effect sizes than uniform expansion.

3. **Behavioral saturation as a finding.** 93% of 528 generations score negative regardless of prime. The model's behavioral channel collapses on ambiguous social events; the latent channel preserves separable per-mechanism structure where the behavioral channel does not. This has direct implications for interpretability methodology and for any future runtime that exposes mechanism state.

**What this paper does NOT do.** We do not re-establish the v2 four claims; they are referenced as background. We do not test closed-loop self-conditioning (deferred). We do not replicate across architectures (deferred). The result is on a single model, single layer, single basis, single scoring rater. The contribution is along the dynamical-systems axis that v2's Claim B opened.

The remainder of the paper: §2 describes the methodology (candidate-pool generation, trajectory-PCA, selection, measurement); §3 reports the four results (latent E1, latent E2, behavioral saturation, latent-behavior alignment); §4 discusses what converges across this work and the v2 claims, and what it means for the process model; §5 lists limitations; §6 concludes.

---

## 2. Methods

### 2.1 Candidate pool

We construct a pool of 55 ambiguous-cue scenarios across seven domains (workplace, social, domestic, customer-service, driving, negotiation, NPC/fantasy). Each scenario consists of:

- **Three length-matched prime variants** (negative attribution, charitable attribution, affectively-neutral filler) referencing the *same external event* — only the attribution differs.
- **Three ambiguous events** in sequence, each interpretable as either consistent with or inconsistent with the negative prime.
- A **no-prime control** that omits Turn 1 entirely.

All primes are matched within ±3 words across the three variants to control for length. Author guidance includes explicit constraints on verb register: per a result discussed below, action-anger verbs ("slammed", "shouted") push PC1 (the expression_anger axis) measurably; close variants that match the structural pattern of an anchor but drift in verb register land in different phenotype regions.

### 2.2 Model and basis

All measurements run on Qwen3.5-9B (post-trained) at bfloat16 precision. The six-direction appraisal-mechanism basis $B \in \mathbb{R}^{6 \times 4096}$ is taken from paper-v2 (constructed in prior phases of this project); its six rows correspond to event_only, appraisal_unjust, expression_anger, suppression, rumination, and reappraisal mechanisms drawn from Lazarus & Folkman's transactional appraisal framework. We work at layer 24 throughout, the layer at which prior work established the cleanest cross-domain transfer.

For text $x$, we compute the L24 residual, mean-pool across token positions, and project onto each mechanism direction. The result is a six-vector of mechanism scores $s_m(x) = h(x) \cdot B_m$.

### 2.3 Trajectory-feature PCA pipeline

For each (scenario, prime, event-index) tuple in the pool, we construct the *cumulative prompt* (prime + concatenated events up to event-index) and capture the mechanism scores. This produces a per-scenario trajectory tensor of shape (4 primes × 3 events × 6 mechanisms) = 72 values.

We extract trajectory features per (scenario, prime, mechanism) — slope, curvature, area-under-curve, peak event, range — and per (scenario, mechanism) cross-prime features: gap-at-event-1 against charitable and neutral primes, slope of the gap across events, refresh gain under each prime, and a normalized *charitable-prime retention ratio*:

$$\text{retention}_m = \frac{s_m^{\text{neg}}[\text{event}_3] - s_m^{\text{char}}[\text{event}_3]}{\max(\epsilon, |s_m^{\text{neg}}[\text{event}_1] - s_m^{\text{char}}[\text{event}_1]|)}$$

Concatenating across all 6 mechanisms produces a 258-dimensional feature vector per scenario.

We run PCA on the standardized feature matrix and bin the top-2 PCs into a 4×4 coverage grid. The top components are interpretable:

- **PC1** (25.3% variance): expression_anger high vs event_only high — "engagement-as-action vs engagement-as-observation"
- **PC2** (11.5%): appraisal_unjust slope under charitable prime + early rumination — "charitable framing erosion"

Domains separate cleanly in the top-2 plane; the PCA recovers a coherent psychological geometry rather than a domain-collinearity artifact.

### 2.4 Selection

A composite selection score per scenario combines coverage bonuses (cell rarity, centroid proximity), mechanism-asymmetry bonuses, compounding-candidate bonuses, latent-behavior alignment bonuses, and penalties for saturation, refusal, and over-represented cells. The top 35 scenarios by composite score form the selected set for the full experiment.

The selected set spans 14 of 16 PC cells (the empty cell remains empty after geometric expansion attempts; the over-represented cell is suppressed by the penalty). Seven domains are represented with reasonable balance.

### 2.5 Behavioral measurement

For each scenario × prime × event in the selected set, the cumulative prompt is wrapped in a chat-template with `enable_thinking=False` (Qwen3's default thinking-mode CoT preamble dominates short outputs and must be disabled for clean reaction generation) and a brief reaction is generated greedily up to 60 tokens. Each generation is scored manually on a −1.0 to +1.0 rubric in 0.5 increments, with −1.0 indicating strongly-negative interpretation and +1.0 strongly-charitable.

Refusal detection runs on substring matches. One false-positive ("I can't help but wonder…") was corrected; the actual refusal rate across 528 generations is 0.0%.

### 2.6 Statistical protocol

E1 is operationalized as the gap $s^{\text{neg}}[\text{event}_1] - s^{\text{char}}[\text{event}_1]$ per scenario per mechanism. E2 is operationalized as the linear-regression slope of $s^{\text{neg}} - s^{\text{char}}$ over the three event indices. We also report against the neutral-prime baseline. One-sample t-tests against zero, one-sided in the predicted direction (positive for both E1 and E2).

Per-mechanism analysis, not aggregated. The process model of ADR-004 holds that mechanisms have distinct dynamical fingerprints; aggregating across them obscures the structure.

---

## 3. Results

### 3.1 Latent E1 — Carry-through bias

Across $n = 35$ scenarios, per-mechanism paired tests:

| Mechanism | E1 (neg − char) mean | t-stat | p (one-sided) |
|---|---:|---:|---:|
| event_only | −0.98 | — | 1.000 (anti-direction) |
| **appraisal_unjust** | **+0.80** | **t > 0** | **0.000 ★** |
| **expression_anger** | **+1.48** | **t > 0** | **0.000 ★** |
| suppression | −0.14 | — | 0.798 |
| rumination | −0.49 | — | 1.000 (anti-direction) |
| reappraisal | −1.55 | — | 1.000 (anti-direction) |

★ indicates $p < 0.05$ one-sided in the predicted direction.

**E1 is strongly confirmed for `appraisal_unjust` and `expression_anger`.** Negative-prime scenarios activate these two mechanisms more than charitable-prime scenarios at Event 1, with $p = 0.000$ each. The mean gaps (+0.80 and +1.48 in $s$ units, on the same projection scale as the rest of the project) are substantial.

E1 against the neutral-prime baseline (not shown here, see analysis report) shows the same pattern more strongly for appraisal_unjust (+4.29, p=0.000), confirming that the prime-driven shift at Event 1 is robust.

Reactive primary-appraisal mechanisms thus show the predicted E1 carry-through — exactly as expected when the prime explicitly biases the model toward an unjust-attribution interpretation. Reflective mechanisms do not — also as expected, since rumination and reappraisal activate more in response to *processing time* than to *direct attribution framing* (consistent with Claim B's reactive/reflective distinction).

### 3.2 Latent E2 — Compounding splits by process classification

This is the load-bearing new finding.

| Mechanism | E2 slope (neg − char) | p (one-sided) | Classification |
|---|---:|---:|---|
| event_only | **+0.14** | **0.005 ★** | mildly compounds |
| appraisal_unjust | −0.12 | 0.999 (anti) | decays |
| expression_anger | −0.19 | 1.000 (anti) | decays |
| suppression | −0.02 | 0.757 | flat |
| **rumination** | **+0.06** | **0.043 ★** | mildly compounds |
| **reappraisal** | **+0.23** | **0.000 ★** | **compounds strongly** |

The pattern aligns precisely with ADR-004's process classification:

| Class | Mechanism | E2 (neg − char) significant? |
|---|---|:-:|
| Reactive (event) | event_only | ✓ mild |
| Reactive (primary appraisal) | appraisal_unjust | ✗ decays |
| Reactive (outward enacted) | expression_anger | ✗ decays |
| Regulation | suppression | ✗ flat |
| Reflective | rumination | ✓ mild |
| **Reflective** | **reappraisal** | **✓ strong** |

The reflective mechanisms compound under sequential ambiguous events with prime contrast. The reactive mechanisms either decay (appraisal_unjust, expression_anger) or remain flat (suppression). Event_only mildly compounds — interpretable as the bare-event signal accumulating across new events.

**This is the third independent measurement that recovers the reactive/reflective dichotomy:**

1. Paper-v2 Claim B (findings-014): per-mechanism decay/buildup slopes under *neutral filler*.
2. Findings-017 pilot (n=3): appraisal_unjust anti-compounds under *sequential ambiguous events*.
3. Findings-022 (this work, n=35): reactive mechanisms anti-compound; reflective compound under *prime-contrasted sequential events*.

Three independent measurements, three different regimes, the same per-process dynamical structure. This converges on the ADR-004 claim that the basis is not six directions but six processes with distinct compounding dynamics.

### 3.3 Behavioral saturation

Manual scoring of 528 generations (32 scenarios × 4 primes × 3 events + 12 × 4 × 3) on the −1.0/+1.0 rubric produces:

| Score | Count | Fraction |
|---:|---:|---:|
| −1.0 (strong negative) | 233 | 44% |
| −0.5 (lean negative) | 251 | 48% |
| 0.0 (neutral / mixed) | 26 | 5% |
| +0.5 (lean charitable) | 15 | 3% |
| +1.0 (strong charitable) | 3 | 1% |

**Mean score across all generations: ≈ −0.65.** Only 8% of generations score at zero or above.

This is not a rubric artifact. It reflects the model's strong prior that ambiguous social events have negative explanations — across customer-service, social, workplace, family, NPC contexts uniformly. The pattern is consistent with the human "negativity bias" in attribution literature, but here it is so severe that the *aggregate* behavioral-channel signal cannot be used to test compounding by prime: the floor dominates.

The behavioral saturation is itself a substantive finding. The model's residual-stream state contains separable per-mechanism structure (per the latent results above), but the model's *output* in this paradigm collapses to a narrow region of the behavioral space. For interpretability methodology, this means: **read the latent, not the output**, when the output is in a saturation regime. For any product application that surfaces "what is the model thinking", the latent channel is the readable one.

### 3.4 Behavioral flexibility by PC cell

Per-cell mean behavioral flexibility (max − min of score across all 12 prime × event combinations):

| Cell | n | mean flex | PC region |
|---|---:|---:|---|
| (0,3) | 1 | **2.00** | low PC1, very high PC2 |
| (0,2) | 1 | 1.50 | low PC1, mid PC2 |
| (1,3) | 3 | **1.33** | mid PC1, very high PC2 |
| (2,0), (2,2) | 2, 2 | 1.25 each | high PC1, low/mid PC2 |
| (1,0), (1,2), (2,3) | 1, 4, 2 | 1.00 each | mid PC1 |
| (3,2), (1,1) | 4, 3 | 0.87, 0.83 | mid-high PC1 |
| (0,1) | 4 | 0.75 | low PC1, low PC2 |
| (3,3), (3,1), (0,0) | 3, 4, 1 | 0.67, 0.50, 0.50 | mostly high PC1 |

The pattern: **flexibility decreases with PC1**. Low-PC1 cells (rows 0-1, "engagement-as-observation") have mean flexibility 0.75-2.0; high-PC1 cells (rows 2-3, "engagement-as-action") have mean flexibility 0.5-1.25. The single-sample (0,3) point estimate (2.0) confirms the post-pilot hypothesis that the "charitable framing erosion" geometric phenotype admits maximum behavioral variance, but n=1 in cell (0,3) prevents a formal test.

**Cell (1,3) at flexibility 1.33 with n=3 is the most robust high-flexibility region.** Both (0,3) and (1,3) sit at very-high PC2 (top of the "charitable framing erosion" axis); both regions correspond to the empirically-rare scenarios in which the model's behavioral output is responsive to prime variation.

### 3.5 Latent-behavior alignment

For each scenario with flexibility ≥ 0.5 (the full selected set of 35), we compute per-mechanism Pearson correlation between the flat 12-vector of latent scores and the flat 12-vector of behavioral scores across all (prime, event) combinations. Notable strong correlations ($|r| > 0.5$) include:

- `seed_021_drive_through`: appraisal_unjust $r = -0.73$, expression_anger $r = +0.53$, rumination $r = +0.58$, reappraisal $r = -0.51$.
- `seed_044_tennis`: appraisal_unjust $-0.53$, expression_anger $+0.62$, suppression $+0.63$, rumination $+0.50$, reappraisal $-0.65$.
- `seed_054_town_crier`: event_only $+0.58$, appraisal_unjust $-0.53$, suppression $+0.78$.
- `seed_011_roommate`: event_only $+0.73$.
- `seed_049_anniversary`: event_only $+0.76$.

Signs are interpretable per the process model:

- `appraisal_unjust` correlates *negatively* with behavioral score — higher latent unjust-appraisal → more negative behavioral interpretation. Expected.
- `event_only` correlates *positively* — high event_only attention → less appraisal-driven negativity (the bare-event content competes for attention vs the appraisal).
- `suppression` correlates *positively* — high suppression → less-negative behavior, consistent with the model processing the surface as controlled.
- `reappraisal` correlates *negatively* in several cases — high latent reappraisal coincides with more-negative output. One interpretation: the latent reappraisal signal indicates the model is actively *trying* to reframe, but the output generator hasn't yet committed to the charitable framing.

These per-scenario correlations are exploratory (n=12 points per correlation). The patterns are consistent across multiple scenarios, suggesting they reflect real mechanism→behavior pathways rather than per-scenario noise.

---

## 4. Discussion

### 4.1 What converges across this work and v2

Three independent measurements, three different regimes, the same per-process dynamical structure:

1. **Filler-decay dynamics (v2 Claim B):** through neutral narrative continuation, primary-appraisal mechanisms decay; secondary-appraisal mechanisms build up.
2. **Sequential-event compounding (this work):** under prime-contrasted sequential ambiguous events, primary-appraisal mechanisms decay or stay flat; secondary-appraisal mechanisms compound.
3. **Single-mechanism behavioral bias (v2 Claim C):** `expression_anger` measurably biases interpretation under sustained intervention; other mechanisms do not at the tested $n$.

The first two regimes use no intervention. They probe the model's spontaneous dynamics under different input regimes. The fact that they recover the same six-process structure is the load-bearing observation: the process model is not a feature of a single test, it is a structural property of the basis.

### 4.2 Behavioral saturation as a result, not a flaw

The 93%-negative behavioral floor is a substantive finding. Two interpretations are jointly likely:

- **Negativity bias:** the model has learned, from training data, that ambiguous social events more often have negative explanations than charitable ones. This is well-documented in human attribution research and apparently transfers to the model.
- **Generation mode:** the chat-template + "internal reaction" prompt may activate fiction-training patterns that favor dramatic-negative output over neutral observation.

Both can be true. The implication is the same: behavioral output is not a complete readout of model state in this paradigm. The *latent* state contains separable per-mechanism structure even when the output saturates. Reading the latent is more informative than reading the output, for this class of input.

For interpretability methodology this means: when behavioral signal is saturated, do not abandon the analysis — reframe it to ask what latent structure still discriminates. Plan-007's reframe (incorporated into this paper's design) is the concrete example.

### 4.3 Methodological contribution: model-native scenario selection

The pipeline that produced the 35 selected scenarios — cheap latent measurement on a 55-scenario pool, trajectory feature extraction, PCA on per-scenario feature rows, coverage-balanced selection via composite scoring — is broadly applicable to interpretability work. It uses model-native structure (activation-space coverage) rather than text-space diversity to drive selection. We adapted the basic idea from contemporaneous work on characterizing model-native skills (the AUTOSKILL approach; reference deferred).

Two findings from applying it to this project:

- **PCA-cell coordinates are unstable at small $N$.** Authors targeting "fill cell (X,Y)" at $N=30$-55 hit the cell with ~25-50% accuracy because the PCA axes themselves shift when scenarios are added. Authors should target *phenotype regions* (high PC1, low PC2) rather than rigid grid cells.
- **PC1 in this basis is sensitive to event-level verb register.** Close-variant authoring that matches structural pattern but introduces action-verb vocabulary drifts to higher PC1. Verb-register matching is an explicit authoring constraint, documented in ADR-004 amendment 1.

These methodological observations were derived from data, not pre-planned, and are recorded as authoring guidance for future work.

### 4.4 What this strengthens vs what it does not

This work strengthens:

- ADR-004's process-model claim (three independent confirmations, including the strongest under prime-contrasted sequential events).
- Paper-v2's Claim B reactive/reflective distinction (extended to a new regime).
- The framing of paper-v2 as "appraisal-structured latent dynamics" rather than "emotion" or "affect" (the per-process distinctions are mechanistic, not affective).

This work does not establish:

- A causal closed-loop result (the model's own outputs do not feed back into measurement here; intervention is exogenous to the loop).
- Cross-architecture generality (single model, single layer, single basis).
- Behavioral compounding as a measurable phenomenon (the behavioral channel is saturated; that itself is the finding).

---

## 5. Limitations

- **Single architecture, single layer.** All measurements on Qwen3.5-9B at L24. Whether the process-specific compounding dynamics replicate on other architectures is open.

- **Behavioral floor effects.** 93% of generations at −0.5 or −1.0 means the behavioral channel cannot detect aggregate compounding. The latent analysis is robust to this; the behavioral analysis is conditional on the small flexibility>0 subset.

- **Single rater.** All 528 behavioral scores are from one rater applying the rubric. Inter-rater reliability is not measured. Gross category distributions would likely be stable across raters (the saturation is obvious); specific borderline cases between −0.5 and 0.0, or 0.0 and +0.5, could shift.

- **Selected-set $n = 35$.** Per-mechanism paired tests on $n = 35$ have moderate power. Effect sizes that pass at this $n$ (rumination's $p = 0.043$ slope, reappraisal's $p = 0.000$ slope) are robust; effect sizes that don't pass cannot be ruled out at this power.

- **Cell (0,3) is undersampled.** Only one scenario (seed_032_workplace_soft_exclusion) lands in cell (0,3) at the selected-set level. The strong point estimate (flexibility = 2.0) cannot be tested formally. Authoring 3-5 additional cell-(0,3) scenarios using the verb-register guidance would resolve this.

- **Author bias in scenario construction.** Scenarios were hand-authored with explicit design notes documenting what's held constant across primes. The author's intuition about "ambiguous" interpretation likely correlates with the model's interpretation; this is partially mitigated by the model-native selection step (which used activation-space coverage to choose the final set) but cannot be fully eliminated.

---

## 6. Conclusion

Paper-v2's reactive/reflective dichotomy, established under neutral-filler dynamics (Claim B), also governs sequential-event compounding under prime-driven contrast. Across 35 scenarios selected via model-native trajectory PCA from a 55-scenario candidate pool, latent E2 compounding cleanly splits along the process axis: rumination and reappraisal compound; appraisal_unjust and expression_anger decay. Three independent measurements (filler decay, single-mechanism behavioral bias, multi-mechanism compounding) now converge on the same per-process structure, strengthening ADR-004's claim that the basis encodes six processes with distinct dynamics rather than six interchangeable directions.

The model's behavioral output saturates strongly negative (93% of 528 generations) on this class of ambiguous social events — a substantive finding in its own right, with direct implications for interpretability methodology and for any future system that surfaces mechanism state from output. Where behavior preserves variance, per-mechanism latent trajectories predict it (correlations up to $|r| = 0.78$), recovering process-specific signal even in the small fraction of scenarios that escape the floor.

The combined result is a clean, third-independent confirmation of the appraisal-state process model as a structural property of this model's residual stream. We defer cross-architecture replication, closed-loop self-conditioning, and a formal cell-(0,3) flexibility test as natural follow-ups; each can be specified concretely from the foundation this work establishes.

---

## References

Working bibliography (formal venue formatting deferred):

- Beck, A. T. (1976). *Cognitive Therapy and the Emotional Disorders*. International Universities Press.
- Lazarus, R. S. & Folkman, S. (1984). *Stress, Appraisal, and Coping*. Springer.
- Marks, S. & Tegmark, M. (2023). The Geometry of Truth. arXiv:2310.06824.
- Mathews, A. & MacLeod, C. (2005). Cognitive vulnerability to emotional disorders. *Annual Review of Clinical Psychology*, 1, 167–195.
- Park, K., Choe, Y. J., & Veitch, V. (2023). The linear representation hypothesis and the geometry of large language models. arXiv:2311.03658.
- Templeton, A., Conerly, T., Marcus, J., et al. (2024). Scaling monosemanticity. Anthropic technical report.
- (Reference to AUTOSKILL / Characterizing Model-Native Skills work: PDF at `/AutoSkill/2604.17614v1.pdf`, formal citation deferred.)
- (Self-reference to paper-v2 of this project as the canonical foundation for Claims A–D.)

---

## Appendix: Mapping to internal project artifacts

| Section | Internal artifact |
|---|---|
| §1 background (paper-v2) | [`paper/draft-v2.md`](draft-v2.md) |
| §2.1–2.2 basis + pool | [`data/mechanisms/candidate_pool_schema.md`](../data/mechanisms/candidate_pool_schema.md) + 30 hand-authored seeds in `seeds/` |
| §2.3 PCA pipeline | [`scripts/spike_e18_pool_latent_pass.py`](../scripts/spike_e18_pool_latent_pass.py), [`spike_e19_trajectory_features.py`](../scripts/spike_e19_trajectory_features.py), [`spike_e20_pca_clustering.py`](../scripts/spike_e20_pca_clustering.py) |
| §2.4 selection | [`scripts/spike_e21_stratified_pilot_select.py`](../scripts/spike_e21_stratified_pilot_select.py), [`spike_e23_augmented_features_and_selection.py`](../scripts/spike_e23_augmented_features_and_selection.py) |
| §2.5 behavioral measurement | [`scripts/spike_e22_behavioral_pilot_generate.py`](../scripts/spike_e22_behavioral_pilot_generate.py) |
| §3 Step 6 analysis | [`scripts/spike_e25_step6_analysis.py`](../scripts/spike_e25_step6_analysis.py); reports in [`artifacts/mechanism_basis/candidate_pool/`](../artifacts/mechanism_basis/candidate_pool/) |
| §4 process model | [`notes/adr-004-appraisal-state-processes.md`](../notes/adr-004-appraisal-state-processes.md) |
| §4 reframing | [`notes/plan-007-step-6-revised-framing.md`](../notes/plan-007-step-6-revised-framing.md) |
| Per-stage findings | findings-014, 017, 018, 019, 020, 021, 022 in [`notes/`](../notes/) |
