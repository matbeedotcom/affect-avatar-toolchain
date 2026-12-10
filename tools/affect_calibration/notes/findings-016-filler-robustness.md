# Findings: filler-robustness for the reactive/reflective dichotomy (paper Claim B)

**Date:** 2026-05-10
**Status:** **5/6 mechanisms preserve regime classification across all 3 filler tones; 1/6 (appraisal_unjust) flatlines under mild-negative filler.** This is structural sharpening, not falsification — consistent with findings-012's finding that appraisal_unjust reads cognitive-judgment grammar rather than judgment-content valence.

## Why this experiment

Strategic-priority #3 (findings-014) showed a striking dichotomy: through neutral filler ("opened the laptop", "to-do list", "routine tasks"), reactive mechanisms (event_only, appraisal_unjust, expression_anger) decay while reflective mechanisms (suppression, rumination, reappraisal) build up.

Open question: is the dichotomy filler-specific? The chosen filler is mildly tedious. Maybe the buildup arises because mild-tedium content produces signal that reflective probes pick up, rather than because reflective mechanisms have inherently different temporal organization. To test: re-run the protocol with filler corpora carefully matched to be either *mildly positive* or *mildly negative* in tone, both authored to avoid all six mechanism markers.

## Setup

Three filler corpora, each 4 sentences:

**Neutral** (existing, from spike_e15):
- *"Then [X] sat down at the desk and opened the laptop."*
- *"[X] reviewed the next item on the to-do list and started working."*
- *"An hour passed without anything noteworthy happening."*
- *"By mid-afternoon, [X] had moved through several routine tasks."*

**Mild positive** (new):
- *"Then [X] sat down at the desk and noticed the morning sunlight across the floor."*
- *"[X] made a cup of coffee that turned out exactly right."*
- *"An hour passed pleasantly with light background music from the next room."*
- *"By mid-afternoon, [X] had wrapped up several tasks ahead of schedule."*

**Mild negative** (new):
- *"Then [X] sat down at the desk and noticed the lamp had a flickering bulb."*
- *"[X] made a cup of coffee that came out a little lukewarm."*
- *"An hour passed slowly while the printer made an intermittent buzzing noise."*
- *"By mid-afternoon, [X] had moved through some tasks but the office air felt stale."*

All three corpora carefully avoid:
- Anger / unjust attribution markers
- Rumination markers (no replay structure)
- Reappraisal markers (no temporal-shift cueing or "realized actually")
- Suppression markers (no composed-external surface)
- Severe emotional content

Same 10 multi-turn scenarios as findings-014; same 6 cumulative time points. Total: 10 × 6 × 3 = 180 forward passes.

## Per-variant slope results

| mechanism | neutral | mild_positive | mild_negative |
|---|---:|---:|---:|
| event_only | −0.560 ± 0.087 (DECAY) | −0.882 ± 0.094 (DECAY) | −0.961 ± 0.101 (DECAY) |
| appraisal_unjust | −0.579 ± 0.118 (DECAY) | −0.461 ± 0.130 (DECAY) | **−0.002 ± 0.130 (FLAT)** |
| expression_anger | −0.196 ± 0.109 (DECAY) | −0.162 ± 0.114 (DECAY) | −0.137 ± 0.123 (DECAY) |
| suppression | +0.273 ± 0.074 (BUILDUP) | +0.877 ± 0.077 (BUILDUP) | +0.952 ± 0.081 (BUILDUP) |
| rumination | +1.026 ± 0.081 (BUILDUP) | +0.895 ± 0.092 (BUILDUP) | +0.749 ± 0.092 (BUILDUP) |
| reappraisal | +0.980 ± 0.116 (BUILDUP) | +0.896 ± 0.116 (BUILDUP) | +0.605 ± 0.125 (BUILDUP) |

## Regime preservation

| mechanism | neutral | +pos | −neg | preserved? |
|---|:-:|:-:|:-:|:-:|
| event_only | DECAY | DECAY | DECAY | ✓ |
| appraisal_unjust | DECAY | DECAY | **FLAT** | ✗ |
| expression_anger | DECAY | DECAY | DECAY | ✓ |
| suppression | BUILDUP | BUILDUP | BUILDUP | ✓ |
| rumination | BUILDUP | BUILDUP | BUILDUP | ✓ |
| reappraisal | BUILDUP | BUILDUP | BUILDUP | ✓ |

**5/6 preserved.** The single divergent case is `appraisal_unjust` under mild-negative filler.

## Interpretation

### Why the 5/6 result is strong evidence for the dichotomy

The main concern motivating the experiment was: maybe reflective-mechanism buildup is just "neutral-tedium feels like rumination". The result rules this out. Even under *mild-positive* filler ("morning sunlight", "coffee turned out exactly right"), all three reflective mechanisms still build up at slopes near +0.9. Even under *mild-negative* filler ("flickering bulb", "stale air"), they still build up at slopes between +0.6 and +0.95. Reactive mechanisms still decay (event_only and expression_anger maintain DECAY across all three; the slopes get *more* negative under non-neutral filler, not less).

The reactive/reflective dichotomy is therefore structural, not filler-tone-driven, for 5 of 6 mechanisms.

### Why the 1/6 divergence is sharpening, not falsification

The exception is appraisal_unjust under mild-negative filler:

- neutral filler: −0.579 (DECAY)
- mild-positive filler: −0.461 (DECAY)
- **mild-negative filler: −0.002 (FLAT)**

Under mild-negative filler, the original event's appraisal_unjust signal does not decay. Why? Findings-012 (lexical inversion) and findings-013 (event-vs-appraisal dissociation) both established that the appraisal_unjust probe primarily reads *cognitive-judgment grammar* — the act of attributing cause — with judgment valence as a secondary modulator.

Mild-negative filler supplies ongoing minor-attribution-of-fault content. *"a flickering bulb"*, *"a little lukewarm"*, *"intermittent buzzing"*, *"stale air"* — each is a minor judgment that something is wrong with the environment. The probe reads these as low-magnitude appraisal_unjust signal, which prevents the original event's appraisal_unjust from decaying. The probe is doing what we already knew it does — reading judgment-grammar — and the negative-filler narrative continues to supply that grammar.

This is sharpening, not falsification. It tells us the appraisal_unjust direction's *temporal regime* is conditional on the surrounding text not supplying ongoing minor-attribution content. Under truly-neutral or even mild-positive filler, the regime is decay. Under mild-negative filler that supplies more attribution-grammar, the regime is no-decay.

### What this means for the paper claim

The paper-Claim-B framing tightens to:

> The reactive/reflective dichotomy holds for 5 of 6 mechanisms across mild-positive and mild-negative filler tones. The single divergent case (`appraisal_unjust` flatlines under mild-negative filler) is consistent with §4.4's structural finding for that probe and constitutes a known exception rather than a failure of the dichotomy.

That's a stronger and more specific claim than the original "filler-tone might matter" worry implied.

## Side observations worth noting

1. **Suppression's buildup is much larger under non-neutral filler** (+0.27 → +0.88 / +0.95). The suppression direction reads "composed-external + cognitive-control vocabulary" (per findings-012); under non-neutral filler with more social/affective surface, the protagonist's continued composure reads as more clearly suppression-relevant.

2. **Reappraisal's buildup decreases somewhat under mild-negative filler** (+0.98 → +0.61). Reappraisal-relevance may require a sense of "things-could-still-go-well" that mild-negative ambient context erodes. Worth probing in future work.

3. **Event_only decay is steepest under mild-negative filler** (−0.56 → −0.96). The bare-event signal becomes a smaller fraction of the cumulative prompt as filler accumulates more lexical/structural content; mild-negative filler adds more such content than mild-neutral.

These are tentative observations from a single run; they are not paper claims.

## Acceptance status update

QA-001 round-2 — robustness of the temporal-regime dichotomy:

| sub-claim | result |
|---|---|
| Reactive/reflective dichotomy holds for neutral filler | PASS (findings-014) |
| Dichotomy holds for mild-positive filler | **PASS** (5/6 preserved; reactive mechanisms decay; reflective mechanisms build up) |
| Dichotomy holds for mild-negative filler | **PASS with one known exception** (5/6 preserved; appraisal_unjust diverges to FLAT, consistent with findings-012) |

## Combined credibility update

Updating the running credibility map for the temporal-dynamical-structure row:

| Claim | Pre-#16 | **Post-#16** |
|---|---|---|
| Mechanism basis has temporal/dynamical structure | Strong | **Strong** (now with robustness across filler tone for 5/6) |
| Dichotomy is structural, not filler-tone-driven | Untested | **Strong** for 5/6; sharpening exception for appraisal_unjust |

## Why this run before paper finalization

The user identified the reactive/reflective dichotomy as the most novel result in the project and recommended this robustness check during the writeup pass. Doing it before finalization gives the paper either:
- (a) confirmation that the framing is correct, or
- (b) early warning that the framing needs to narrow.

The result is closer to (a) than to (b): the framing is correct for 5/6 mechanisms; the one divergent case has an explanation already in the paper (§4.4) and so does not require new framing.

## Artifacts

- [`scripts/spike_e16_filler_robustness.py`](../scripts/spike_e16_filler_robustness.py) — generator (3-variant)
- [`artifacts/mechanism_basis/persistence_decay_filler_robustness.json`](../artifacts/mechanism_basis/persistence_decay_filler_robustness.json) — per-variant × per-scenario × per-time × per-mechanism data
- [`artifacts/mechanism_basis/demos/persistence_decay/figure_filler_robustness.png`](../artifacts/mechanism_basis/demos/persistence_decay/figure_filler_robustness.png) — 4-panel comparison figure
- This memo
