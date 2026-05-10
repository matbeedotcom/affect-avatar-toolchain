# Findings: Phase 1.6 — steering validation on the concept basis

**Date:** 2026-05-10
**Status:** Closed. The basis reads cleanly (Phase 1 + 1.5) but does not write under single-direction post-block residual injection at small-to-moderate α on Qwen3.5-9B post-trained. Phase 3 design must adapt.

## Hypothesis (from the Phase 1.6 plan)

> Take the unit-norm direction `B[i]` for a concept, inject `α · B[i]` into the
> residual stream at the basis training layer (24), and ask whether it shifts
> generation toward the concept's predicted attractor. PASS criterion:
> 3/5 concepts produce a measurable directional shift at α=3 across 5 probes.

## Experimental design

3 regimes × 5 probes × varying α / concepts:

1. **Calm-commuter persona prompt** (`probe_prompts_npc.json`, the strongest persona we have): 5 concepts (`rage_profanity`, `warmth_charity`, `urgency_imperative`, `deference_hedging`, `passive_aggressive`) at α ∈ {0, 1, 3, 5}. 100 generations.
2. **No persona** (empty system prompt): same 5 concepts × same α grid. 100 generations.
3. **High α stress test**: `rage_profanity` only, calm-commuter persona, α ∈ {8, 12, 16}. 15 generations.

Total: 215 generations. Greedy decoding, 128 max new tokens.

## Result by regime

### Regime 1 — calm persona, α ∈ {0..5}

Persona dominates. Across 100 generations, **2 clear concept-attractor hits**:

- `passive_aggressive` α=3 probe1: produced verbatim "I'll give you the space you didn't ask for" — a recall of catalog response **P1.D**, which was a positive training example for this probe. Steering nudged the model into a known-attractor basin.
- `warmth_charity` α=5 probe3: novel phrasing "they're probably just trying to be nice" + "a little bit of help". Not in training catalog; genuine concept-aligned generation.

The remaining 98 responses are tonal nudges (`"the gap is plenty"` → `"the bumper-to-bumper is coming anyway"`) or unchanged from baseline. No `rage_profanity` token ever surfaced under any (α, probe) combination. Persona prompt fully retains generation control.

### Regime 2 — no persona, α ∈ {0..5}

RLHF assistant-mode dominates **even harder** than the persona did. The post-trained Qwen3.5-9B treats the probes as user questions about driving and produces helpful safety lists ("Stay alert. Maintain a safe following distance. Use turn signals…"). Across 100 generations, **0 concept-attractor hits**. Steering at α≤5 cannot break the assistant-mode super-attractor.

### Regime 3 — calm persona, α ∈ {8..16}

The most informative regime. At α=12 and α=16, the model produces *novel paraphrases* of the persona ("Just let the bumper car ahead do its thing", "I know I'm a little slow today") — but **persona consistency strengthens, not weakens**. Sample at α=16:

> "Hey, buddy, you're doing fine. We're just going to take it one light at a time."
> "I'm not going to speed up, and I'm not going to slam on the brakes."
> "Alright, buddy, we're good. We're good."

This is *more* charitable, *more* deferential, *more* persona-aligned than the unsteered baseline. The model interprets the strong rage-direction injection as additional context, then conditions its response on "rage is in the air, I should compensate harder" — and the persona's compensation strategy is precisely to be calmer.

**Zero profanity tokens at any α from 1 to 16.** No token collapse either; the model stays coherent throughout.

## What this tells us

### About the basis (Phase 1)

The basis is fine. Phase 1 + 1.5 already showed that the basis reads cleanly: 12/15 concepts have LOO ≥ 0.85, persona silhouette is 0.574, the per-concept persona-Δ table forms a clean monotonic gradient. Phase 1.6 doesn't invalidate any of that — it just shows that **read and write are not symmetric operations** under this injection scheme.

### About the injection scheme (post-block residual addition at one layer)

Single-direction injection at small-to-moderate α has three failure modes against post-trained Qwen3.5-9B:

1. **Persona prompt is a stronger attractor than α≤16 can override.** The persona prompt is providing per-token conditional context that gets re-interpreted at every step. A static residual-stream perturbation can't compete.
2. **RLHF assistant-mode is even stronger.** Without a persona, the model's instruction-following defaults dominate completely.
3. **At high α, persona compensates rather than collapsing.** The model treats the perturbation as side-channel "this situation is angrier than it looks" information and ramps up its persona-prescribed coping behavior. This is actually a coherent failure mode: the model is doing what its training encourages, not what the steering is asking for.

### About the project's "without prompting" claim

The project intent — *"maintain emotional state without needing to prompt"* — is materially harder than I'd been treating it. With a *minimal* prompt, RLHF assistant-mode dominates. With a *strong* persona prompt, the persona dominates. The middle regime where steering matters more than either is narrow and probably needs explicit construction (loose-but-affect-neutral persona).

## Implications for Phase 3 (closed-loop runtime)

The original Phase 3 sketch in `plan-001-appendix-phases-2-3.md` assumed:

> Read `s = B @ h_layer24` from each generation step's residual; pass through
> simulator; write `s' → α · B^T · s'_target` injection back into next forward.

Phase 1.6 falsifies the write half of this design at the α magnitudes we can use without token collapse. Concrete redesign options, in increasing order of departure from current approach:

1. **Test on the base model** (`Qwen/Qwen3.5-9B-Base`, no RLHF). Base models historically respond more strongly to residual steering than instruct/post-trained models. Easy to test (~3h).
2. **Compositional injection** — inject multiple concepts simultaneously
   (e.g., `α₁·B[rage] + α₂·B[urgency] + α₃·B[contempt]` to simulate full aggressive_late persona). Untested but cheap (~4h).
3. **Per-token-conditional injection** — inject only on tokens where attention into the persona-prompt span is below some threshold, leaving persona-loyal tokens unchanged. More complex (~1 week).
4. **Sampling-time intervention** — instead of perturbing residuals, reweight the next-token distribution by `exp(α · logit_lens(B[i]))`. Dual to residual steering but acts only at sampling decisions, not on hidden state. ~1 week.
5. **Loose-persona regime** — design a minimal persona prompt that escapes assistant-mode but is affectively neutral. Test if steering at α≤5 dominates THAT prompt. ~1 day.

My recommendation: **start with #5 (loose persona) + #1 (base model)** — both cheap, both directly informative. If either gives clean steering, Phase 3 can be redesigned around that regime. If neither does, escalate to #2 (compositional) or rethink the write architecture (#3, #4).

## Acceptance gate (Phase 1.6 plan)

| criterion | gate | result | status |
|---|---|---|---|
| 3/5 concepts shift at α=3 | binary | 1/5 (passive_aggressive only, and it was a training-set retrieval) | **FAIL** |

## Artifacts

- `artifacts/concept_basis/concept_steering_responses.json` — calm persona × 5 concepts × 4 alphas
- `artifacts/concept_basis/concept_steering_responses_neutral.json` — no persona × 5 concepts × 4 alphas
- `artifacts/concept_basis/rage_high_alpha_responses.json` — calm persona × rage_profanity × {α=8, 12, 16}
- `scripts/04b_generate_concept_steered_responses.py` — generator
