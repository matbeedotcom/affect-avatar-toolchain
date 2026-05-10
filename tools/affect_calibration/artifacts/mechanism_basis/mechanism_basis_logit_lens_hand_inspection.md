# Mechanism basis logit-lens hand inspection

**Source:** `qwen3.5-9b-post_layer24_mechanism_basis_logit_lens.json`
**Method:** Simple projection `logits = W_U @ B[i]` (skips L25–L27 like the concept basis lens did).

**Tags:** `clean` = top-K reads as a coherent structural cluster matching the mechanism description; `mixed` = some on-pattern tokens, some structural/cross-lingual junk; `contaminated` = no on-pattern signal.

| # | mechanism | logit-lens tag | top tokens (8 +) | notes |
|---:|---|---|---|---|
| 1 | event_only | **clean** | ` unexpectedly`, ` today`, ` неожиданно`, ` errone`, ` reportedly`, ` notoriously`, `意想不到的`, ` promptly` | textbook event-onset markers (`suddenly` in 3 languages) |
| 2 | appraisal_unjust | **clean** | ` intentional`, ` deliberate`, `故意`, `既然是`, `故意的`, ` unfair`, ` manip`, `既然如此` | exactly the markers in the description: deliberate / unfair / manipulative / since-it-is reasoning |
| 3 | expression_anger | **clean** | ` loudly`, ` немедленно`, `尔顿`, ` angrily`, `锦涛`, ` contesta`, ` прекратить`, `り返` | `loudly`, `angrily`, `немедленно (immediately)`, `contesta (disputes)`, `прекратить (stop)` — outward-action markers; couple of name-fragment tokens mixed in |
| 4 | suppression | **mixed** | ` cheeks`, `ync`, ` visibly`, `这个回答`, `诀窍`, `ประสาน`, ` acompañ`, `yntax` | `cheeks` and `visibly` are body-language markers (the visible-external half of the suppression structure); rest is fragmentary. Negative pole `嚷 (yell)`, `吵 (loud)`, `upsetting` is on-target as anti-suppression |
| 5 | rumination | **clean** | ` endlessly`, ` obsess`, ` constantly`, `一遍`, `一道道`, `脑子里`, ` tirelessly`, `不停的` | every single one is a persistence marker. `endlessly / obsess / constantly / again / in the mind / non-stop`. Anti-pole `随即 / 立即 / immediately / immediate` confirms — exact opposite of rumination is "immediate / right then" |
| 6 | reappraisal | **clean** | ` reconsider`, ` needing`, ` actually`, ` priorities`, `没那么`, `不再`, `不那么`, ` rather` | reframe markers: `reconsider / actually / not so / no longer / rather` |

## Tally

- **clean:** 5/6 (event_only, appraisal_unjust, expression_anger, rumination, reappraisal)
- **mixed:** 1/6 (suppression)
- **contaminated:** 0/6

## Comparison to affect basis (Phase 1)

| basis | clean | mixed | contaminated |
|---|---:|---:|---:|
| affect (15 concepts) | 9 | 4 | 2 |
| **mechanism (6 mechanisms)** | **5** | **1** | **0** |

The mechanism categories read **dramatically cleaner** through the simple logit-lens. Two likely reasons:

1. **Structural markers are token-level.** Mechanism descriptions specified explicit verbs/phrases (`kept replaying`, `loudly`, `reconsider`, `intentional`) — the probe directions align with single tokens. Affect concepts like `passive_aggressive` and `monologue_addressee` are sentence-level rhetorical patterns; the residual signal exists but doesn't read out as clean tokens.
2. **Wider category gaps.** Mechanism categories (event vs. appraisal vs. expression vs. persistence vs. recovery) are functionally distinct cognitive operations, while affect attractors (`equanimity`, `passive_aggressive`, `dismissive_fine`) shade into each other.

## Pairwise cosines

| metric | result | gate |
|---|---:|---|
| pairs with cos > 0.7 | **0** | ≤2 |
| pairs with cos > 0.85 | **0** | 0 |
| max off-diagonal cos | 0.000 | — |
| pairs with cos < −0.3 | 0 | (informational) |

All 6 mechanisms are essentially orthogonal in residual space. **Independence criterion 3 PASSES strongly.**

The lack of anti-correlated pairs is interesting — for the affect basis we found `rage ↔ calm`, `contempt ↔ calm` at strong negative cosines. The mechanism basis has no such oppositions: `expression_anger` is not "anti-suppression" in residual space, even though they're conceptual opposites in the regulation literature. This suggests the model encodes mechanisms as *operations*, not as a polarity continuum.

## Plan-002 acceptance status (Phase 1.7)

- **Tier 1 (probe quality)**: 6/6 LOO ≥ 0.85, 5/6 holdout ≥ 0.75 → **PASS** (target 4/6 each)
- **Tier 1b (logit-lens semantic coherence)**: 5/6 clean, 1/6 mixed → **PASS-equivalent** (no explicit tier-1b gate, but the 5/6 clean is strong)
- **Tier 2 (cross-domain transfer)**: not yet tested — Task 4/5 followup
- **Tier 3 (multi-turn persistence)**: pending — Task 7
- **Pairwise independence**: 0 high-cos pairs → **PASS**

## Suppression — what's going on?

Suppression is the only `mixed` mechanism. The probe does well on LOO (0.956) and holdout (0.857), so it's classifying correctly — but the linear direction it learned doesn't align with surface-token meaning at this layer's projection through the unembed.

The corpus pattern for suppression is: **composed-surface + "but/while" + felt-internal**. That's a *contrastive* sentence structure, not a single-token pattern. The probe likely keys on residual patterns from the contrast itself ("but" / "while" / clause-shift markers), which don't read out as cleanly through the unembed.

This is consistent with what we saw on the affect basis for `passive_aggressive` — sentence-level rhetorical patterns are the probe categories that show "mixed" logit-lens but solid behavioral classification.

Recommendation: keep suppression in B. Probe LOO + holdout pass. The logit-lens being mixed is an interpretability limitation, not a basis defect.
