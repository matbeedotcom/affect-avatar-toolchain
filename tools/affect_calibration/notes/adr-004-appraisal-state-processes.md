# ADR-004 — Reframe: appraisal-state processes, not emotion vector

**Date:** 2026-05-10
**Status:** Accepted (working architectural model going forward)
**Supersedes:** Implicit "emotion basis" / "emotion vector" framing from ADR-002 vocabulary; refines ADR-003 ("appraisal mechanism evidence").
**Triggered by:** Pilot results from plan-005 + cumulative findings 011–017 + reviewer reframe pass on 2026-05-10.

## Context

The project has, until now, oscillated in implementation language between calling its central artifact a "6-direction emotion basis", a "mechanism basis", an "appraisal axis", and a "latent state". The paper-v2 freeze locked the *external* term to "appraisal-structured latent dynamics", but the *internal* mental model — and any forthcoming runtime architecture — has not been explicitly stated. This ADR states it.

The data we now have makes a stronger claim possible than "emotion vector":

- **Lexical inversion (findings-012)** showed each mechanism reads a *different structural pattern* (replay-loop, cognitive-judgment grammar, composed-external surface, outward-action vocabulary, reframe structure). They do not read the same axis with different content.

- **Persistence decay curve (findings-014)** showed each mechanism has a *different temporal profile* through neutral filler — slopes range from −0.58 (event_only, strongest decay) to +1.03 (rumination, strongest buildup).

- **Filler-robustness (findings-016)** showed each mechanism has *different sensitivity to context tone* — appraisal_unjust flatlines under mild-negative filler while expression_anger maintains its decay; suppression's buildup magnitude triples under non-neutral filler; reappraisal's buildup attenuates.

- **Sequential compounding pilot (findings-017, latent only)** shows each mechanism has a *different refresh response to repeated ambiguous events* — appraisal_unjust gap narrows across events (regression toward steady state); reflective mechanisms behave differently again.

What these say together is structural, not metaphorical: **the six mechanisms are not six values along one axis; they are six processes with distinct dynamics.** Each has its own persistence profile, its own context sensitivity, its own behavioral leverage, its own refresh trigger.

A vector model ("the model's emotion is at coordinate (a,b,c,d,e,f)") loses this. A process model preserves it.

## Decision

Going forward, the project's internal architectural model is:

> A set of partially-independent **appraisal-state processes**, each with distinct dynamical fingerprints along four dimensions:
>
> 1. **Persistence** — how long state stays elevated through neutral continuation (Claim B regime; per-mechanism slope)
> 2. **Refresh sensitivity** — what surrounding context grammar tops up the state (filler-robustness divergence; new finding)
> 3. **Behavioral leverage** — whether and how strongly latent state translates into output bias (Claim C single-mechanism positive)
> 4. **Temporal profile** — onset latency, decay shape, buildup curvature, recovery latency

The basis $B \in \mathbb{R}^{6 \times 4096}$ remains the read/write interface to these processes. But $B$ is the *projection apparatus*, not the *state*. The state at any moment is better described as the joint trajectory across all six processes than as a 6-vector at one timestep.

## Consequences

### For terminology

| Use | Avoid |
|---|---|
| "appraisal-state process" / "process" | "emotion vector" / "emotion direction" |
| "mechanism's persistence profile" | "the value of mechanism X" |
| "refresh sensitivity to context tone" | "current emotional state" |
| "behavioral leverage of mechanism X" | "X is on / X is firing" |
| "trajectory across mechanism Y" | "snapshot of mechanism Y" |

The paper's external term ("appraisal-structured latent dynamics") still works — *dynamics* is the load-bearing word and is consistent with the process model.

### For new experiments

1. **Trajectories are first-class objects.** Always store the full per-event sequence, not just endpoint values. Compute slope, curvature, AUC, peak timing, recovery latency per process per scenario.

2. **Refresh sensitivity becomes a measurable property.** Define `refresh_gain(mechanism, context_grammar) = Δ s_mechanism after context containing mechanism-compatible structure`. Findings-016's appraisal_unjust × mild-negative cell is the prototype.

3. **Latent and behavior are separate measurement layers.** Never collapse them into one scalar. Each process has its own latent persistence and its own behavioral leverage; these can dissociate (and per findings-015, do).

4. **Per-process analysis, not per-axis analysis.** Statistical tests should be paired within mechanism, not aggregated across mechanisms.

### For runtime architecture (if/when we build one)

A naive runtime might track `current_emotion_state ∈ ℝ^6` updated each turn. The process model says: track instead a per-mechanism trajectory buffer, with per-mechanism update rules that depend on (a) the mechanism's persistence profile, (b) the current context's refresh-grammar match for that mechanism, (c) the mechanism's behavioral-leverage coefficient (zero for some).

This is a more powerful runtime because:
- Different mechanisms decay/refresh on different schedules without forcing a single decay constant
- Behavioral output is gated by per-mechanism leverage, not by aggregate state magnitude
- Closed-loop dynamics admit per-process analysis (which process amplifies, which damps)

### For paper Claim B (already in v2)

No change required to v2. The v2 framing of "distinct temporal regimes" is consistent with the process model. ADR-004 just makes the implication explicit.

### For Claim B's reactive/reflective dichotomy

The dichotomy is preserved as a useful abstraction but is not the deepest cut. The deeper view is "six processes with continuously-varying persistence and refresh profiles" rather than "two families." The dichotomy holds because three processes happen to have negative persistence slopes and three have positive slopes; this is an empirical regularity, not a structural commitment.

### For plan-005 / sequential compounding

The pilot's result (E1 strong on appraisal_unjust latent; E2 anti-confirmed — gap narrows across events) is reinterpreted under the process model as: **the appraisal_unjust process has a self-decay term that dominates over the refresh from ambiguous events, so prior-prime state regresses toward steady state.** This is consistent with appraisal_unjust's reactive (decay) classification in findings-014. No surprise; the pilot just measured the same property in a new paradigm.

The interesting follow-up is therefore not "does appraisal_unjust compound" (probably no, by design) but "**which processes refresh under ambiguous-event content?**" — a question that only the process model surfaces clearly.

## Why this ADR now

Three converging signals:

1. The pilot result on appraisal_unjust would otherwise have looked like a disappointment ("E2 not confirmed"). Under the process model it is exactly the predicted result, and the *real* questions become visible.
2. Multiple findings (012, 014, 016, 017-pilot) consistently show per-mechanism heterogeneity that an axis model cannot represent.
3. Forthcoming work (plan-006 candidate-pool selection, any runtime, any closed-loop test) needs a stable architectural model to design against.

## What this ADR does NOT change

- The basis $B$ itself. Same six unit-norm rows, same construction protocol, same $h \cdot B_m$ projection.
- The paper-v2 external claims. All four claims phrased in v2 are consistent with the process model.
- Existing data artifacts. Latent captures are valid as measurements of per-process state at the captured timepoint.
- The intervention protocol ($\delta = \alpha B_m$). This is the *write* operation of one process; it remains valid.

The change is conceptual: how we *think about* and *design from* the basis. Not what the basis is.

## Amendment 1 (2026-05-10): PC1 verb-register sensitivity

Empirical finding from priority-B authoring round (findings-020): when authoring close variants of an anchor scenario, the variants drifted along PC1 even when matching the anchor's structural pattern. Root cause: PC1 in the trajectory-feature PCA loads heavily on `expression_anger`, which is sensitive to event-level verb register at the surface lexicon — *"step out"*, *"lean against"*, *"walk back toward"*, *"glance"* shift PC1 measurably even when the narrative shape is held constant.

**Authoring constraint:** Match the anchor's verb register, not just its structural pattern. When close-variant authoring is needed to fill a target PC1 region:

- Audit the anchor's events for action verbs (mover, body, motion); preserve density in variants.
- Audit for cognitive-judgment verbs (noticed, saw, realized, received); preserve density in variants.
- A variant that increases the action-verb count or decreases the cognitive-judgment-verb count vs the anchor will drift to higher PC1.

**Use of PCA for targeting:** PC1×PC2 cell coordinates are unstable across pool-size changes (axes and bin edges shift with N). Use PCA for *phenotype-region* selection, not exact-grid-cell authoring. Targets like "low PC1, high PC2 region" are more robust than "cell (0,3)".

This amendment does not alter ADR-004's core decision; it adds a concrete authoring constraint derived from the process model.
