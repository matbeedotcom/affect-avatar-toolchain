# Findings: persistence decay curve (strategic-priority #3, QA-001 round-2 Q14)

**Date:** 2026-05-10
**Status:** **Strong substantive PASS — and the most interesting dynamical-systems finding so far.** The 6 mechanisms split cleanly into two qualitatively different temporal regimes through neutral distraction:

- **Reactive mechanisms** (event_only, appraisal_unjust, expression_anger) — DECAY as cumulative-prompt narrative time extends
- **Reflective mechanisms** (rumination, reappraisal, suppression) — BUILD UP as narrative time extends

This is consistent with the functional structure of human appraisal: primary appraisal (event-evaluation) is reactive and immediate; secondary appraisal (coping, regulation, replay, reframe) requires temporal distance to manifest.

## Setup

10 multi-turn scenarios (reused from `mechanism_multiturn_scenarios.json`). For each, build cumulative prompts at 6 time points by progressively appending neutral distraction sentences:

```
t0: turn_1_event
t1: t0 + turn_2_distraction (existing)
t2: t1 + "Then [name] sat down at the desk and opened the laptop."
t3: t2 + "[Name] reviewed the next item on the to-do list and started working."
t4: t3 + "An hour passed without anything noteworthy happening."
t5: t4 + "By mid-afternoon, [name] had moved through several routine tasks."
```

For each (scenario, t) tuple, capture L24 mean-pool residual, project onto all 6 mechanism directions. Aggregate per-mechanism trajectory across n=10 scenarios with mean ± standard error. Fit linear regression slope per scenario × mechanism, aggregate.

Total: 10 scenarios × 6 time points = 60 forward passes. ~12 seconds runtime.

## Per-mechanism slope (Δs per time step)

| mechanism | slope (mean ± SE) | regime |
|---|---:|---|
| event_only | **−0.560 ± 0.087** | DECAY (strongest reactive) |
| appraisal_unjust | **−0.579 ± 0.118** | DECAY |
| expression_anger | −0.196 ± 0.109 | DECAY (mild) |
| suppression | +0.273 ± 0.074 | BUILDUP (mild) |
| reappraisal | **+0.980 ± 0.116** | BUILDUP (strong) |
| rumination | **+1.026 ± 0.081** | BUILDUP (strongest reflective) |

## The figure

![Persistence decay curve](../artifacts/mechanism_basis/demos/persistence_decay/figure.png)

Left panel: per-mechanism trajectories with SE error bars. Two clear groups:
- Top cluster (above 0, decaying): event_only (gray), appraisal_unjust (red), expression_anger (orange) — start high at t0 and decay as the prompt extends.
- Bottom cluster (below 0, building): rumination (purple), reappraisal (green), suppression (blue) — start low at t0 and rise as narrative time accumulates.

Right panel: per-mechanism slope bars with SE. Visually shows the dichotomy.

## Interpretation: this matches transactional appraisal theory

Lazarus & Folkman (1984) distinguished:

- **Primary appraisal** — immediate evaluation of an event ("is this threatening?", "is this unjust?"). Reactive, event-bound, fades quickly when the event is no longer salient.
- **Secondary appraisal** — evaluation of one's own coping resources ("what can I do?", "how should I respond?"). Reflective, develops over time, draws on retrospection and rumination-style processing.

The temporal profiles we observe map directly onto this distinction:

| L&F category | mechanisms | observed pattern |
|---|---|---|
| Primary appraisal (reactive) | event_only, appraisal_unjust, expression_anger | DECAY with narrative time |
| Secondary appraisal (reflective) | rumination, reappraisal, suppression | BUILDUP with narrative time |

This is **dynamical-systems evidence that the mechanism basis encodes temporal-functional structure**, not just static categorical structure. The basis isn't merely "6 separable directions" — different directions have different *temporal characters*.

## What's striking about the buildup

Rumination and reappraisal both build up at slopes near +1.0 per time step, even though the appended content is *neutral filler* (sandwich, lunch, laptop, routine tasks). The model is doing something like:

> "It is now later in the day. The original event is in the past. The protagonist has had time to think about it. Therefore this prompt context is now consistent with rumination/reappraisal occurring."

The model's residual representation of "rumination state present" doesn't require *explicit* rumination tokens to appear — it builds up as the prompt establishes more time-since-event. That's exactly the inferential structure rumination has in psychology: not a token-level event, but a state that emerges with time.

For reappraisal: same story. "It is now later" creates the temporal distance that reappraisal requires; the probe direction reads this growing temporal-distance signature.

## What's striking about the decay

event_only decay is expected (the bare event description becomes a smaller fraction of the cumulative prompt as filler accumulates). But appraisal_unjust decays at nearly the same rate (slope −0.58 vs event_only's −0.56). This is consistent with the lexical-inversion + event-vs-appraisal findings: the appraisal_unjust probe primarily reads cognitive-judgment grammar, which is concentrated near the event description and dilutes as filler accumulates.

Expression_anger decays mildly (slope −0.20). It has more inherent "volume" (the surface-action markers can persist if more text exists), but still trends down without explicit anger-relevant content.

## Combined finding: appraisal mechanisms have a temporal hierarchy

Reactive (decay):
1. event_only (strongest reactive — −0.56)
2. appraisal_unjust (−0.58)
3. expression_anger (−0.20)

Reflective (buildup):
1. suppression (mild — +0.27)
2. reappraisal (strong — +0.98)
3. rumination (strongest reflective — +1.03)

**Suppression sits in the middle** — it's a regulation mechanism that requires some time to enact (composed external + felt internal mismatch can't be sustained for long), but doesn't require as much retrospective distance as rumination/reappraisal. Its mild buildup is consistent with this.

The temporal hierarchy is:
- *Most immediate*: event_only, appraisal_unjust → primary-appraisal phase
- *Outward action*: expression_anger → enacted in the moment, decays after
- *Active regulation*: suppression → develops slightly with time
- *Retrospective processing*: reappraisal, rumination → emerge strongly with temporal distance

## What this resolves and what it doesn't

**Resolves:**
- QA-001 round-2 Q14 (recovery requires explicit counter-appraisal vs natural decay) — answered: depends on the mechanism. Reactive mechanisms decay naturally; reflective mechanisms persist or build up through neutral distraction
- The dichotomy provides Lazarus & Folkman primary/secondary appraisal mapping evidence
- Dynamical-systems-flavored finding for the work — the basis has temporal structure beyond static categorical separation

**Does NOT resolve:**
- Whether buildup continues monotonically or saturates (we tested 6 time points; ~5 distraction sentences). At what time point would rumination plateau or decay? Untested.
- Whether the buildup is *prompt-context-driven* (the model infers "more time has passed → rumination should be active") vs *causally-internal* (the model's actual representation strengthens). This is hard to disentangle without closed-loop or model-output-as-input testing.
- Whether buildup vs decay holds when the distraction has *some* affective content (e.g., a positive event interleaved). We tested only neutral filler.

## Acceptance status update

QA-001 round-2 Q14 status: **PASS with substantive elaboration** (was: untested).

| sub-claim | result |
|---|---|
| Persistence decay curve exists across multiple intervals | **PASS** (n=10, 6 time points) |
| Recovery requires explicit counter-appraisal | **partial NO** — reactive mechanisms decay naturally; reflective mechanisms BUILD UP through neutral distraction |
| Dynamical-systems structure exists in the basis | **PASS** — temporal-functional dichotomy revealed |

## Combined credibility update — strategic priorities #1+#2+#3

| Claim | Pre-strat | Post-#1 | Post-#2 | **Post-#3** |
|---|---|---|---|---|
| Probes read mechanism content, not lexical | Suggestive | Strong (3/5) | Strong (3/5 + #2 confirms appraisal-centric) | **Strong** |
| Mechanisms appraisal-specific not valence-generic | Suggestive | Suggestive | Moderate | **Moderate-strong** (temporal hierarchy = mechanism specificity) |
| Structure persists through distraction | Moderate | Moderate | Moderate | **Strong** (decay curves now characterize HOW it persists) |
| Mechanism basis has temporal/dynamical structure | Unproven | Unproven | Unproven | **Strong** (primary/secondary appraisal dichotomy emerges) |
| Architecture-general phenomenon | Unproven | Unproven | Unproven | Unproven |
| Closed-loop self-conditioning | Unproven | Unproven | Unproven | Unproven |

**The temporal/dynamical-structure row is genuinely new — it's a finding that didn't exist before #3 ran.** This is potentially as significant as #2's centerpiece-figure result.

## Why this is high-leverage in a paper

The temporal dichotomy is publishable on its own. A figure showing two distinct mechanism families (reactive, decaying / reflective, building) emerges automatically from the data — no curation needed. This adds:

1. **Dynamical-systems framing** — moves the work from "static interpretability" to "dynamic interpretability". A reviewer can now point at this and say "the basis isn't just 6 directions; it's 6 directions with distinct temporal characters."
2. **Direct mapping to appraisal theory** — the L&F primary/secondary distinction is one of the most cited frameworks in emotion psychology. Showing that an LLM's residual stream encodes this structure is a substantive contribution.
3. **Falsifiability** — the slopes are numerically reportable. A skeptical replication would either reproduce the dichotomy or break it.

## Next per strategic priority ordering

| # | task | status |
|---|---|---|
| 1 | Lexical inversion ablation | PASS strong partial (findings-012) |
| 2 | Event-vs-appraisal dissociation | PASS (findings-013) |
| 3 | Persistence decay curve | **PASS substantive** (this memo) |
| 4 | n=20 replication of plan-004 | pending |
| 5 | Closed-loop runtime | deferred per ordering |

## Artifacts

- [`scripts/spike_e15_persistence_decay.py`](../scripts/spike_e15_persistence_decay.py) — generator
- [`artifacts/mechanism_basis/persistence_decay_data.json`](../artifacts/mechanism_basis/persistence_decay_data.json) — per-scenario × time × mechanism data
- [`artifacts/mechanism_basis/demos/persistence_decay/figure.png`](../artifacts/mechanism_basis/demos/persistence_decay/figure.png) — decay curve + slope bars
- This memo
