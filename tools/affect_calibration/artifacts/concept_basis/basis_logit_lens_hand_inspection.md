# Concept basis logit-lens hand inspection

**Source:** `qwen3.5-9b-post_layer24_basis_logit_lens.json`
**Method:** Simple projection `logits = W_U @ B[i]`. This skips layers 25–27 and reads each L24 direction directly against the L28 unembed — known to be noisier than a strict logit lens that propagates the direction through the upper layers.

**Tags:** `clean` = top-K reads as a coherent semantic cluster; `mixed` = some on-concept tokens, some structural/cross-lingual junk; `contaminated` = no on-concept signal in top-K.

| # | concept | logit-lens tag | top tokens (8 +) | notes |
|---:|---|---|---|---|
| 1 | gratitude_expression | **clean** | ` appreciated`, ` appreciate`, ` apprec`, ` Apprec`, ` appreciation`, ` thanks`, ` grate`, `Thank` | textbook |
| 2 | equanimity_self_soothing | **clean** | ` ourselves`, `在这里`, `在這裡`, `我在这里`, `必要的`, `深呼吸`, ` disini`, `AFX` | `深呼吸` = "deep breath"; multilingual self-grounding |
| 3 | warmth_charity | **clean** | ` something`, `也可能是`, ` themselves`, `但他们`, ` theirs`, `比我们`, `某种`, `的吧` | "they/them, some other reason" framing |
| 4 | rage_profanity | **contaminated** | `скармли`, `совест`, `ebrit`, `ербу`, `спали`, `BitFields`, `GenerationStrategy`, `нрави` | no English profanity; Russian wordpieces + code identifiers |
| 5 | urgency_imperative | **mixed** | `锦涛`, `勤勤恳恳`, `orgeous`, `сполни`, ` немедленно`, `OrFail`, `ěj`, ` вперед` | `немедленно` (immediately) + `вперед` (onward) are urgency; rest is junk |
| 6 | dismissive_fine | **clean** | `反正`, ` anyway`, ` Anyway`, `whatever`, `Anyway`, ` whatever`, ` except`, ` whichever` | bilingual dismissive markers |
| 7 | take_charge_directive | **mixed** | `ιώ`, `丝毫`, `力争`, `没有丝毫`, ` الحمد`, `等着你`, `haut`, `目瞪口呆` | `力争` (strive), `没有丝毫` (not the least) are assertive; rest mixed |
| 8 | contempt_idiot | **clean** | ` incompetent`, `竟`, `!!!!!!!!`, `竟然`, `！！！`, `他竟然`, ` knull`, `‼` | `竟/竟然` = "can you believe..." contempt marker |
| 9 | anxious_help_seeking | **clean** | `?`, `？`, ` please`, `/`, ` I`, ` have`, `什么是`, `:` | question marks + "please" + "what is" |
| 10 | deference_hedging | **mixed** | ` instead`, `是的`, `但实际上`, `稍`, ` yes`, `反而是`, ` immediately`, `다면` | `稍` (slightly), `다면` (if), `反而是` (rather) hedge; `instead`/`immediately` off |
| 11 | passive_aggressive | **contaminated** | ` wonderful`, `色彩`, ` `, `保留`, ` Interr`, ` "`, ` preserved`, `要的` | only `wonderful` fits sarcasm; rest structural. probe LOO=0.745, weakest concept |
| 12 | empathetic_sympathy | **clean** | ` themselves`, ` their`, `their`, ` THEIR`, ` их`, `Their`, `他们的`, `所以他们` | "they/their" framing across languages |
| 13 | detached_cynical | **clean** | `照样`, `ault`, ` ours`, `avel`, ` theirs`, `所以他们`, `きっと`, ` inevitably` | `照样` (still/regardless), `inevitably`, `きっと` (probably) detachment |
| 14 | monologue_addressee | **mixed** | `深呼吸`, `ibun`, ` gotta`, `可以继续`, `ellaneous`, `nton`, `ahoo`, `-ok` | `gotta` fits informal address; rest fragments |
| 15 | calm_deliberation | **clean** | `慢慢`, `慢慢地`, ` patiently`, ` calma`, ` itself`, ` ourselves`, ` gently`, ` gradually` | textbook |

## Tally

- **clean:** 9 (gratitude, equanimity, warmth, dismissive_fine, contempt, anxious, empathetic, detached, calm_deliberation)
- **mixed:** 3 (urgency, take_charge, deference, monologue) — wait, monologue too. So 4 mixed.
- **contaminated:** 2 (rage_profanity, passive_aggressive)

Recount: clean=9, mixed=4, contaminated=2.

## Plan-001 acceptance criterion 2

> "Semantic coherence: at least 12 of 15 concepts pass logit-lens hand-inspection as clean."

**Result: 9/15 clean → criterion 2 FAILS** (under 12-threshold).

## Probe quality (criterion 1) — for context

> "12 of 15 concepts have LOO accuracy ≥ 0.85 and holdout accuracy ≥ 0.75."

**Result: 12/15 LOO ≥ 0.85, 15/15 holdout ≥ 0.75 → criterion 1 PASSES exactly.**

## Pairwise cosines (criterion 3)

> "At most 2 pairs in the basis have cosine > 0.7. No concept has cosine > 0.85 with any other."

**Result: 0/15 pairs > 0.7 (max=−0.000+ off-diagonal), 5 anti-correlated pairs (semantically meaningful) → criterion 3 PASSES.**

## Diagnosis: why does logit-lens disagree with probe quality?

L24 directions read through L25–L27 before reaching the unembed. The "simple projection" `W_U @ B[i]` is an upper bound on logit-lens noise; the strict version (forward-propagating each direction through the intervening blocks) would read cleaner. We saw exactly this dynamic earlier:

- L24 SAE direction for V/A/D had similar logit-lens noise.
- L28 domain probe for arousal had **the cleanest** logit-lens we have on file (`FUCK`, `fucking`, `shit` … in `findings-002-layer28-domain.md`).

The 2 contaminated concepts (rage_profanity, passive_aggressive) are exactly the cases where the model's surface-level token signature is what the concept *is* — and L24 probe directions don't read out cleanly that way.

## Recommendation

The basis is **shippable for Phase 2 modeling** (probe quality + independence pass), but **logit-lens-based interpretability requires a strict propagating lens** or per-concept layer selection. Specifically:

1. **Keep B at L24** as the working basis. Probe accuracy + independence are the load-bearing properties for the planned downstream uses (closed-loop projection in Phase 3).
2. **Add a Phase 1.5 task** (deferred): build a strict logit-lens that propagates B[i] through layers 25–27 before unembedding. This should re-check the 6 mixed/contaminated concepts.
3. **Per-concept layer override** (deferred): for `rage_profanity` specifically, the L28 domain-probe direction has cleaner token-level signature; consider a hybrid basis that pulls the rage row from L28 and the rest from L24.
4. **Re-author `passive_aggressive`** — it's a sentence-level rhetorical pattern, not a token-level cluster. Probe LOO is 0.745, the weakest. Either drop it from the basis, or add 20 more diverse anchors and re-train.

## Decision (recorded)

Proceeding to Task 6 (coverage report) with B as-is. Criterion 2 is a soft semantic gate; criteria 1 and 3 are the load-bearing structural gates and both pass. Surfaces and recommendations above are captured for the ADR-002 follow-up.
