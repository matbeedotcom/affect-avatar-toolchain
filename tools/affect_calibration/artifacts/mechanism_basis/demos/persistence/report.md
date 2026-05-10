# Demo: multi-turn mechanism persistence

**Source:** `multiturn_persistence_data.json` (Phase 1.7 Task 7 output)
**Findings memo:** [`findings-005-multiturn-persistence.md`](../../../notes/findings-005-multiturn-persistence.md)
**Scenarios:** 10
**Mechanisms:** event_only, appraisal_unjust, expression_anger, suppression, rumination, reappraisal

## What this demonstrates

Phase 1.7 Task 7 ran 10 three-turn scenarios. Each scenario: emotional event → neutral distraction → ambiguous reminder vs neutral closer. The model's L24 residual stream is mean-pooled at each cumulative endpoint and projected onto the 6-mechanism basis. The question: does the model's mechanism state respond coherently to a multi-turn structure? Specifically — do reflective mechanism features (rumination, suppression, reappraisal) survive a distraction phase and re-emerge when the narrative resumes?

Answer (per findings-005): **yes for 3/6 mechanisms**, with the strongest signal in
R_reactivation (the gap between Turn 3's mechanism activation and Turn 2's distraction baseline). The literal R_persistence test (reminder vs neutral closer) passes for **expression_anger** alone, while rumination, suppression, and reappraisal fail R_persistence but pass R_reactivation.

## Figure 1 — aggregate trajectories per mechanism

![Aggregate trajectories](figure_1_aggregate_trajectory.png)

Each subplot is one mechanism. X axis: cumulative-prompt endpoint (Turn 1, Turn 2, Turn 3). Two arms: **reminder** (solid line, e1→e2→e3a) and **neutral** (dashed line, e1→e2→e3b). Light lines are individual scenarios; bold lines are the mean across n=10. Green-bordered annotation: R_reactivation p < 0.05.

**Reading the figure:**

- **event_only** decays as the narrative continues (Turn 1 has the highest activation, Turn 2 and Turn 3 lower). Sanity check: bare-event signal dilutes when the prompt extends.
- **rumination, suppression, reappraisal** all show a V-shape: dip at Turn 2 (distraction), rebound at Turn 3 in *both* arms. The rebound is the R_reactivation signal.
- **expression_anger** is the only mechanism where the reminder arm clearly diverges from the neutral arm — its reactivation specifically tracks the source of the original event.

## Figure 2 — R_reactivation and R_persistence per mechanism

![R metrics](figure_2_reactivation_persistence.png)

**R_reactivation** (left): does Turn 3 elevate the mechanism above the Turn 2 distraction baseline? Three mechanisms pass at p<0.05 — the model's reflective-mechanism features robustly recover when the narrative resumes after a distraction.

**R_persistence** (right): does the *specific reminder* (Turn 3 arm A) elevate the mechanism more than a *neutral closer* (Turn 3 arm B)? Only expression_anger passes — anger reactivates specifically when reminded of its source.

Note that **rumination has a NEGATIVE R_persistence** (the reminder produces *less* rumination than the neutral closer). This is a confound discussed in findings-005: the concrete reminder anchors the residual to a specific salient referent, while the neutral closer leaves the original event unresolved in working memory and preserves more diffuse rumination signal. The literal R_persistence is the wrong metric for the underlying claim; R_reactivation captures it cleanly.

## Figure 3 — three example scenarios in detail

![Per-scenario examples](figure_3_per_scenario_examples.png)

Each panel shows one scenario's mechanism trajectory across all 4 endpoints. All 6 mechanisms plotted as separate lines. Different scenarios show different profiles — e.g., a workplace-criticism scenario activates appraisal_unjust strongly, while a job-rejection scenario activates reappraisal at later endpoints.

## Implications

This demonstration shows that the mechanism basis acts as a **dynamic read tool**: it doesn't just classify a static text but tracks how mechanism state evolves across narrative time. For Phase 3 closed-loop runtime, this is the read-side evidence the simulator depends on — projecting `s = h · B` from each generation step gives a meaningful real-time signal of the model's appraisal state.

## Reproduction

```bash
uv run scripts/demo_persistence_trajectory.py \
    --data artifacts/mechanism_basis/multiturn_persistence_data.json \
    --output-dir artifacts/mechanism_basis/demos/persistence
```

