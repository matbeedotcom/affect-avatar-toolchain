# Options: applying Phase 1.6 / 1.7 / 1.8 learnings

> **Status:** Strategic options document, not a plan. For review before committing to a direction.
> **Date:** 2026-05-10
> **Context:** Phase 1.7+1.8 closed (ADR-003). Closed-loop runtime (originally Phase 3) was the obvious next step; we're explicitly considering alternatives.

## What we have

Concrete validated assets, ranked by maturity:

1. **6-mechanism appraisal basis** (`qwen3.5-9b-post_layer24_mechanism_basis.npz`) — 8/9 tier criteria pass; cross-domain perfect; 3/6 mechanisms steerable; SAE-corroborated. The flagship artifact.
2. **15-concept affect basis** (`qwen3.5-9b-post_layer24_basis.npz`) — read-side validated (silhouette 0.574); doesn't steer reliably.
3. **Steering harness** (04b/04c/04d generators, qwen_target.py, multi-direction injection) — fully working PyTorch pipeline.
4. **Multi-turn persistence harness** (spike_e10) — first end-to-end mechanism dynamics test we've built.
5. **Cross-domain validation methodology** (spike_e11) — 36-text driving holdout proved generalization works; reusable for other domains.
6. **SAE feature analysis pipeline** (spike_e9) — encodes residuals through Qwen-Scope SAE, computes axis-loads, finds shared circuits.
7. **Mechanism + affect corpora** — 270 mechanism examples + 270+ affect-attractor examples + driving holdout.
8. **MSP-Podcast prepared dataset** (early Phase 1) — V/A/D-labeled audio, episode-disjoint splits, ready for cross-modal work.
9. **affect_simulator Rust crate** — closed-loop machinery awaiting basis integration.
10. **affect_avatar_toolchain** — VAD anchor lookup + blendshape DiT for facial animation downstream.
11. **whisper-to-vad** model and integration — audio→V/A/D pipeline already wired.

11 finding memos document the journey. ADR-003 establishes the canonical Phase 3 substrate.

## What we learned (the load-bearing claims)

For prioritization purposes:

- **Mechanisms > affects for write-side.** Mechanism categories (suppression, appraisal, expression) steer where affect attractors (rage, calm, gratitude) hit a persona-dominance wall.
- **Cross-domain transfer is essentially free.** Workplace-trained probes classify driving events at AUC ≥0.94. Build mechanism corpora once, deploy across domains.
- **Compositional injection works, with a dominance hierarchy.** Sum-of-directions produces multi-mechanism response on ~20% of affectively-rich probes; single-mechanism dominance on the rest. Phase 3-style closed-loop is feasible but needs per-α calibration.
- **Persona regime matters.** Heavy character prompts (calm_commuter) defeat steering; minimal personas don't.
- **Multi-turn persistence is detectable.** R_reactivation passes for 3/6 mechanisms after a distraction phase. The model has internal analogues of affective carryover.
- **SAE features corroborate mechanism categories with feature-bundle structure.** Mechanisms aren't single neurons; they're bundles of shared circuits (32519 = evaluation; 61697 = intensity). Confirms the user's experiment-spec hypothesis.

These learnings have value beyond closed-loop runtime. Different applications extract different subsets of value.

---

## Decision framework

Before evaluating options, the most useful question is: **what are you optimizing for?**

| optimization target | best options |
|---|---|
| **Validation that the work was worth it** (research credibility, reproducibility) | A1 (publish basis), A2 (research paper), B1 (eval benchmark) |
| **Tangible demo of the project's premise** ("internal state without prompting") | C1 (mini-closed-loop demo), C2 (driver-monologue scene), D1 (animated avatar driver) |
| **Productization / commercial value** | E1 (steering API), E2 (companion-app feature), E3 (LLM customization service) |
| **Maximum reuse of Phase 1's effort** (least new code, fastest ship) | A1, A3 (publish methodology), B1 |
| **Bridge to the multimodal claim** (Phase 2 in miniature) | F1 (audio→mechanism classifier) |
| **Distill into model weights** (avoid runtime steering) | G1 (fine-tuning corpus + small distilled model) |
| **Continue the original ambition** (closed-loop runtime) | H1 (mini-loop), H2 (full Phase 3) |

Most options are *not mutually exclusive* — many can run sequentially or parallel. The grouping below is by category, not by exclusivity.

---

## A. Ship-the-artifact options (low effort, fast output)

These take what's already done and package it for external use. Best if validating-the-work-was-worth-it is the priority.

### A1. Open-source the mechanism basis on Hugging Face

**Pitch:** Release `qwen3.5-9b-mechanism-basis` as a downloadable artifact alongside reproducible training pipeline. Sister to Qwen-Scope SAEs.

**Deliverable:** HF model repo with:
- `mechanism_basis.npz` (the 6-direction matrix)
- `mechanism_corpus.json` + `mechanism_validation_holdout.json`
- All scripts (spike_e7, e8, e9, e10, e11, 04c, 04d) cleaned up
- `README.md` with quickstart + reproduction recipe
- Optional: a small demo notebook showing read+steer+persistence

**Effort:** ~1 week.

**Dependencies:** none — all components exist in this repo.

**Risks:** Repo bloat (the .npz is small but corpus + scripts add up); reproduction-friendliness requires careful README work.

**Value:** Research credibility. Position in the SAE/probe research space. May attract collaborators or feedback.

### A2. Research paper

**Pitch:** Write up Phase 1.6 / 1.7 / 1.8 findings as a paper. Title candidates:
- "Read-Write Asymmetry in Linear Probe Steering of LLM Affect"
- "Appraisal Mechanism Bases Generalize Across Domain in Language Models"
- "Mechanism vs. Affect: When Does Linear Probe Steering Work?"

**Specific contributions:**
1. Affect-attractor steering is dominated by persona prompts even at α=16 (negative result, important).
2. Appraisal-mechanism categories steer where affect doesn't (positive result).
3. Mechanisms transfer across domain at AUC ≥0.94 (generalization result).
4. SAE feature decomposition independently corroborates mechanism categories with shared-circuit structure (feature-bundle result).
5. Multi-turn persistence detectable via R_reactivation (dynamics result).

**Deliverable:** ~10-page paper. Either:
- arXiv preprint
- Workshop submission (NeurIPS interpretability workshops, ICLR Mechanistic Interpretability)
- Blog post + technical report

**Effort:** 2-3 weeks (writeup + 1-2 small additional ablations for figures).

**Dependencies:** A1 helpful but not required.

**Risks:** Writing time. Some findings may need a 2nd model (Llama 3, Mistral) to be publishable as "general claims" rather than "Qwen-specific claims" — adds ~1 week.

**Value:** Research contribution. Public attention. Easier hiring/collaboration leverage.

### A3. Open-source the methodology toolkit

**Pitch:** Generalize the spike scripts into a CLI tool: "given any HF causal LM + a few hours of GPU, build your own mechanism basis."

**Deliverable:** `mechanism-basis-builder` package on PyPI with:
```
mb-builder init --model <hf-model> --output ./my_basis
mb-builder author-corpus  # interactive corpus authoring
mb-builder train --layer 24
mb-builder validate  # logit-lens + cosines + cross-domain
mb-builder steer --mechanism rumination --alpha 5 --prompt "..."
```

**Effort:** 2-3 weeks.

**Dependencies:** A1 is a precursor (the released basis is the reference implementation).

**Risks:** Productization always takes longer than expected. CLI UX is an iteration cycle.

**Value:** Toolkit for researchers who want to study their own models. Maximum methodology reuse. Strong open-source signal.

---

## B. Tell-the-story options (medium effort, broadcasting)

### B1. Affect-state evaluation benchmark

**Pitch:** Publish a benchmark for "does this LLM correctly model emotional appraisal mechanisms?" — turn our 11-finding evidence base into a runnable test suite.

**Deliverable:** A repo (or PyPI package) that scores any LLM on:
- Probe quality (LOO + holdout) on 6-mechanism corpus
- Logit-lens semantic coherence (manual + automated)
- Pairwise independence
- Cross-domain transfer (workplace → driving)
- Multi-turn persistence (R_reactivation)
- Causal intervention (write-side reliability)
- SAE-feature corroboration (if SAE available for the model)

Run the benchmark on 4-5 publicly available LLMs (Qwen3.5-9B, Llama 3.1-8B, Mistral-7B, Gemma 2-9B, etc.) and publish a leaderboard.

**Effort:** 2 weeks (formalize evals + run on 4-5 models).

**Dependencies:** A1 helpful.

**Risks:** Some models may not have SAEs; cross-modal transfer may degrade on smaller models. Manage scope to "what we can run today" rather than "everything possible."

**Value:** A reusable evaluation tool that researchers can cite. Creates a "Phase 1's-evidence-base-as-a-service" leverage point.

### B2. Tutorial / blog series

**Pitch:** Three-part technical writeup that walks through:
1. Why we abandoned the affect basis for steering (Phase 1.6 wall)
2. How mechanism categories steer differently (Phase 1.7 + 1.8)
3. What the mechanism basis tells us about LLM emotion representation

**Deliverable:** Blog posts or thread on the personal blog / Twitter / Hacker News.

**Effort:** ~4 days writing + iteration.

**Dependencies:** none.

**Risks:** Writing time; audience reach is unpredictable.

**Value:** Accessible explanation of the work. Doesn't require academic peer review. Faster to ship than a paper.

---

## C. Tangible-demo options (medium effort, demonstrable value)

These build something concrete you can show (vs. abstract artifacts).

### C1. Mini closed-loop runtime — single-scenario demo

**Pitch:** Build a tiny version of Phase 3 — a single 60-second driver-monologue scenario with 5-7 events, mechanism-basis read+write, demonstrating evolving emotional state without mid-scenario prompts.

This is a *demo* not a full runtime. ~10x less work than the full Phase 3 plan.

**Deliverable:** A standalone Python script + a generated transcript:
```
[scenario start]
event 1: cut-off → [generation with α=0]
event 2: slow traffic → [generation with simulator-driven α_suppression=2]
...
event 7: yellow light → [generation with α_anger=3 + α_appraisal=4]
[scenario end]
```
Plus a recording of the residual mechanism-state vector across the scenario, showing it evolves coherently.

**Effort:** 1-1.5 weeks.

**Dependencies:** ADR-003 design notes are sufficient. The only new thing is wiring up the simulator's appraisal rules (in Python, not Rust).

**Risks:** Stability of the read+write loop (Phase 3 risk #1). May find that 7 events of injection cause drift — informative, possibly negative.

**Value:** First end-to-end demonstration of "emotional state without prompting." Strong proof-of-concept for the project's premise. Big visible win even if it's small in scope.

### C2. Compositional steering demo gallery

**Pitch:** Generate ~50 carefully-chosen showcase examples of mechanism steering: side-by-side comparisons of α=0 vs α=5 single-direction vs joint α=3,3 compositional. Curate the most striking ones into a static gallery webpage.

**Deliverable:** A markdown/HTML gallery with:
- 10-15 single-mechanism showcases (one per cleanly-steered mechanism)
- 10-15 compositional showcases (especially the suppression+anger "anger is hot and sharp, but underneath it, a cold dread" type)
- Brief explanation of what's happening in each

**Effort:** ~3 days (mostly curation; generation infrastructure exists).

**Dependencies:** none.

**Risks:** trivial.

**Value:** Easy to point at. "Look at what mechanism steering does." Concrete artifact that beats any explanation.

### C3. Driver NPC engine integrated with avatar toolchain

**Pitch:** Wire the mechanism basis through to the affect_avatar_toolchain. NPC driver speaks; mechanism state drives avatar facial expression (via VAD anchor lookup + blendshape DiT).

This connects Phase 1's text-side work to the avatar-side work that's been parallel to it.

**Deliverable:** A demo video / interactive scene where:
- A scenario plays through (events triggered by simulator)
- NPC driver speaks (Qwen3.5-9B with mechanism injection)
- Avatar's face animates based on mechanism state → mapped to V/A/D → mapped to facial blendshapes

**Effort:** 3-4 weeks (mechanism-to-VAD mapping + avatar wiring + demo).

**Dependencies:** ADR-003 (done) + affect_avatar_toolchain integration work (existing). Bridge between mechanism state and VAD requires either a learned mapping or a hand-authored rule-based one.

**Risks:** Largest scope of the demo options; many integration surfaces. The mechanism→VAD mapping is novel and may need iteration.

**Value:** Connects two parallel project tracks. Demonstrates the full premise: language model state → emotional state → facial expression, all from inside-out.

---

## D. Distill-into-weights options

Avoids runtime steering entirely by baking the mechanism dynamics into a fine-tuned model.

### D1. Fine-tuning corpus + small distilled mechanism model

**Pitch:** Use the steering harness + mechanism basis to *generate* a training corpus of mechanism-aware internal-monologue responses. Fine-tune a smaller model (Qwen3.5-3B, Llama 3.2-3B) on this corpus. Result: a small model that produces mechanism-aware responses without needing residual injection at runtime.

**Workflow:**
1. Author 100-200 emotional events (events_train.json)
2. For each event, generate responses at α = 0, α_suppression, α_appraisal, α_anger, α_compositional — using the existing harness
3. Filter / curate the best responses per intended mechanism profile
4. Build a fine-tuning dataset: `(prompt, intended_mechanism_profile, response)`
5. Fine-tune Qwen3.5-3B (or another small model) using LoRA
6. Eval: does the fine-tuned model produce on-mechanism responses without residual injection?

**Deliverable:** Fine-tuned LoRA adapter + eval report.

**Effort:** 3-4 weeks.

**Dependencies:** none beyond what we have.

**Risks:** Distillation may not preserve mechanism dynamics — fine-tuning loss is just next-token prediction, not mechanism-state matching. May need a more sophisticated distillation objective.

**Value:** Practical deployment artifact. A small model with mechanism awareness baked in is much easier to use than a large model + steering harness. Possible commercial value.

---

## E. Productization options (higher effort, longer-term)

### E1. Steering API service

**Pitch:** Wrap the mechanism injection harness as a callable API. Users specify mechanism alphas, get steered generations.

```
POST /api/v1/generate
{
  "prompt": "...",
  "mechanism_alphas": {"suppression": 3, "expression_anger": 4},
  "max_tokens": 128
}
→ { "response": "..." }
```

**Deliverable:** A FastAPI server, calibrated alphas, a minimal frontend, deployment infrastructure.

**Effort:** 2-3 weeks (server + frontend + deployment + docs).

**Dependencies:** GPU hosting decisions. The Qwen3.5-9B + injection runs on a 4090 in real-time.

**Risks:** Operational (uptime, GPU costs). User-facing α calibration is non-trivial UX.

**Value:** B2B service. Possible commercial.

### E2. Companion-app feature

**Pitch:** Integrate mechanism steering into an interactive-fiction or RPG-companion product. Users control the character's mechanism state via UI; character's internal monologue reflects it.

**Deliverable:** A feature integration into an existing product (or a new one).

**Effort:** 4-8 weeks depending on integration target.

**Dependencies:** Product partner / target.

**Risks:** Product-market fit; UX research.

**Value:** Direct user-facing application.

### E3. LLM customization service ("personality dialing")

**Pitch:** B2B service: "tune your LLM's personality on a 6-axis appraisal-mechanism scale at inference time, no fine-tuning needed."

**Deliverable:** SaaS offering.

**Effort:** 8+ weeks.

**Dependencies:** all of the above plus business development.

**Risks:** Crowded LLM-services market; differentiation question.

**Value:** Most ambitious commercial option.

---

## F. Multimodal extension options (deferred Phase 2 in mini)

### F1. Audio → mechanism classifier

**Pitch:** Build the cross-modal projection that the original Phase 2 sketched, scoped down to *just classification* — does high-arousal audio activate `expression_anger` features in Qwen residual space?

**Workflow:**
1. Use whisper-to-vad's audio encoder + a small bridge MLP (~10K params)
2. Train bridge on paired (audio_clip, audio_description) examples — synthesize descriptions with Qwen if MSP-Podcast lacks them
3. Test: high-arousal audio clips → bridge → mechanism state. Does it activate expression_anger when humans labeled the audio as angry?

**Deliverable:** Bridge model + cross-modal evaluation report.

**Effort:** 2-3 weeks.

**Dependencies:** MSP-Podcast (done). whisper-to-vad encoder access (done).

**Risks:** Bridge MLP needs paired data; if MSP-Podcast is sparse on text descriptions, bridge training is the long pole.

**Value:** Bridges modalities. Validates the "audio has affective effects" half of the project's foundational claim.

---

## G. Speculative / longer-tail options

### G1. Mechanism-aware RLHF reward

**Pitch:** Use mechanism reads as the *reward signal* for a small RLHF run. Train a model that produces specific mechanism profiles given a target state vector.

**Effort:** 4-8 weeks. **Risks:** RLHF training is finicky; reward hacking. **Value:** Novel methodology if it works.

### G2. Mechanism-based content moderation signal

**Pitch:** Use mechanism reads as a feature in safety pipelines. Detect when an LLM's residuals are in a "rumination" or "expression_anger" pattern and flag.

**Effort:** 4-6 weeks. **Risks:** Heavy validation needed for safety claims. **Value:** Practical safety tool — but needs much more rigor than we have.

### G3. Therapy-companion application

**Pitch:** Use mechanism reads to give a therapy-app character explicit access to its own emotional state, surfacing it to the user.

**Effort:** 6-12 weeks (regulated domain). **Risks:** Regulatory; heavy validation. **Value:** Actually-meaningful mental health application — but huge responsibility.

---

## H. Continue-original-path options

### H1. Mini closed-loop demo

Same as **C1** above. The original Phase 3 trimmed to a single scenario. Reasonable hedge if you're partly bought-in on closed-loop but don't want to commit to the 3-week version.

### H2. Full Phase 3 closed-loop runtime (per ADR-003)

The originally-planned thing. ~3 weeks of work; fully designed.

**Effort:** 3 weeks. **Risks:** Stability of read+write loop, dominance hierarchy cascading, persona drift across long scenarios. **Value:** The original ambition; biggest impact if it works.

---

## Recommendation matrix

If you can pick exactly **one** option for the next 1-2 weeks:

| if your priority is... | pick... |
|---|---|
| validate the work was worth it (research credibility) | **A2** (paper) — but **A1** is the precursor |
| ship something small and concrete | **C2** (showcase gallery) — fastest visible win |
| prove the project's premise empirically | **C1** (mini closed-loop) — directly demonstrates "no prompting" |
| broadest reusable artifact | **A3** (methodology toolkit) — turns Phase 1's effort into a tool many can use |
| commercial traction | **E1** (steering API) |
| connect to avatar toolchain | **C3** (driver NPC engine) |

If you can pick exactly **two**:

| sequence | rationale |
|---|---|
| **A1 then A2** | Publish the basis, then paper builds on it. Lowest-cost research credibility path. |
| **C2 then A1** | Gallery demos motivate the artifact release. Fast-then-slow ship pattern. |
| **C1 then A2** | Mini-closed-loop generates novel data → that data is the centerpiece of the paper. Story-driven path. |
| **B1 then A2** | Eval benchmark establishes the artifact's value across models → paper presents the cross-model findings. Maximum-evidence-density path. |
| **F1 then C3** | Audio classifier + driver NPC engine → multimodal driver demo. Avatar-toolchain-aligned path. |

If you want to **continue to closed-loop**:

- **H1** (mini) is the safer hedge — 1-1.5 weeks, gets the core demo.
- **H2** (full) is the original plan — 3 weeks, full runtime.
- The mechanism basis is more than ready; ADR-003 provides the design.

---

## What I would NOT recommend now

- **G1, G2, G3** (speculative options) — too many open questions, too much new infrastructure. Park as "future work" pointers in any paper or readme.
- **E3** (full LLM customization service) — ambitious commercial play that needs business development first; not the right next step from a research-and-demo standpoint.
- **D1** (fine-tuning distillation) — interesting but would compete with the steering harness's purpose. The whole *point* of Phase 1 was that runtime steering works; baking it into weights makes the basis a supplement to the model rather than its own object. Unless commercial pressure points to small-model deployment, save this for later.

---

## What's NOT in this options list (and why)

- **More Phase 1 ablations** (suppression L28 hybrid, action-anchored rumination probes, 3-way+ compositional injection) — these are valuable but better included as work *inside* whichever option we pick (e.g., the paper benefits from a suppression L28 ablation; the closed-loop benefits from compositional 3-way validation).
- **Affect-basis follow-up work** — ADR-002 had open iteration paths. ADR-003 demoted the affect basis; the mechanism basis is now canonical for write-side. Affect-basis follow-ups don't have a clear customer.
- **Pretty visualizations / dashboards** — would be nice to have but cuts across many options. Build whichever specific viz an option needs (paper figures, gallery cards, demo recording) rather than building a general dashboard.

---

## Decision points to surface for your review

1. **Optimization target** — which of the framework rows in §"Decision framework" best describes what you want to maximize over the next 4-12 weeks?
2. **Time horizon** — 1-2 weeks (A1, C2), 2-4 weeks (A2, A3, B1, C1, C3, D1, F1, H1, H2), or 4+ weeks (E1, E2, etc.)?
3. **Publish vs ship vs both** — paper-driven (A2, B1) vs. demo-driven (C1, C2, C3) vs. product-driven (E1, E2)?
4. **Avatar toolchain integration** — is connecting back to the affect_avatar_toolchain a goal? If yes, C3 is the natural fit.
5. **Anything missing** from the option set? (E.g., I haven't considered "stop here, package nothing" — but that's also a valid choice.)

Once those are answered, the recommendation collapses to 1-2 options and we draft a focused plan for them.
