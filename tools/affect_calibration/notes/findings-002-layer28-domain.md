# Findings: Layer-28 domain probe validation

**Status:** Closes the layer-24 vs layer-28 sweep for the V/A/D-as-bipolar-axis hypothesis. Informs the concept list authored in `plan-001-multidim-affect-basis.md` Task 1.

**Artifacts read:**
- `artifacts/llm_directions/qwen3.5-9b-post_layer28_domain_logit_lens.json`
- `artifacts/llm_directions/qwen3.5-9b-post_layer28_domain_npc_alpha{1,2,3}.0_responses.json`

## 1. Probe regression quality (response-mean residuals at L28)

| axis | n_samples | best_alpha | cv_r² |
|---|---|---|---|
| V | 45 | 0.01  | 0.868 |
| A | 34 | 100.0 | 0.922 |
| D | 39 | 100.0 | 0.863 |

All three regress well. A is highest (matches the L24 result — A is the easiest single axis to find).

## 2. Logit-lens semantics (what each direction promotes in vocabulary)

### A — clean rage vs. softened-deliberation
- **Top+ (top-30):** ` FUCK`, ` fucking`, ` Fuck`, ` Fucking`, ` fuck`, `Fuck`, ` fucked`, ` fucks`, ` shit`, `fuck`, ` cazzo`, ` retarded`, ` bitch`, ` piss`, `牛逼`, ` damn`, `老子`, ` pussy`, ` WTF`, `shit`, ` asses`, `asses`, `allah`, ` Abort`, `黄花`, ` retard`, `四肢`, ` Fucked`, ` bloody`, `远远不够`.
- **Top−:** ` lo`, ` Lo`, ` loos`, `Lo`, ` loosely`, `lo`, ` gent`, `悄悄`, ` tid`, ` their`, ` …`, `况`, `互`, ` theirs`, `意外`, ` gre`, `其自然`, `我该`, ` odd`, `我的手`, `避免出现`, `……`, `对方的`, `不太`, `招手`, `我应该`, ` elog`, `不由`, ` encouraging`, `เท`.
- **Read:** strongest A+ direction we have. It captures profane high-arousal anger. A− is hedged/quiet/deferential — but partly via structural artifacts (` lo`, `Lo`, `lo` look like over-indexed wordpieces from the L28 unembed; treat as suggestive, not load-bearing).

### V — anti-rage on the negative pole, abstraction on the positive pole
- **Top+:** ` just`, `rawl`, ` solely`, ` simply`, ` merely`, `just`, `-kind`, ` ours`, ` out`, ` entirely`, `的可能性`, `循`, `派`, ` all`, ` drive`, ` purely`, ` wholly`, `Drive`, ` kind`, ` both`, ` opportunity`, ` much`, ` straight`, ` possibility`, ` Neves`, `单纯的`, `HEMA`, ` posibilidades`, `全部内容`, `平`.
- **Top−:** `exists`, ` fucked`, ` FUCK`, ` fucks`, `hart`, `customize`, ` fokus`, `吃过`, `focus`, `迟`, `thinking`, `幸福快乐`, `脑筋`, `听说过`, ` focus`, ` Forgot`, `问题和`, `responsive`, `ึก`, ` terkena`, `被逼`, ` Fokus`, `ỗ`, `_fast`, `Exists`, `focused`, `.pan`, `adic`, `!"`, `fast`.
- **Read:** **L28 V is not "happy" vs "sad".** Top+ is generic abstraction/quantifier tokens (`just`, `simply`, `merely`, `solely`, `entirely`, `purely`, `wholly`, `kind`); top− is dominated by rage profanity again, plus `focus`/`focused`/`fast`. So the V direction is **closer to "abstract-detached vs. visceral-engaged"** than to valence in the Russell sense. A V+ steer pulls toward generic/distancing language, not positive affect.

### D — assertive-dismissive vs. cautious-preparatory, contaminated with A
- **Top+:** ` fucking`, ` fine`, ` shit`, ` FUCK`, ` fucked`, ` irrelevant`, ` gonna`, `fine`, ` Fucking`, `牛逼`, ` Fine`, `Fuck`, `ignor`, ` intelligent`, `Fine`, `做着`, `到你的`, `无视`, ` Fuck`, `可悲`, `凡人`, ` fuck`, ` Fucked`, `要继续`, `fuck`, `wan`, `你却`, `遍历`, ` travers`, `思考`.
- **Top−:** `额外`, `efore`, `严格要求`, ` unsuccessfully`, `_extra`, ` Extra`, ` beforehand`, `_KIND`, `上添花`, `트리`, `于人`, `偷偷`, `.success`, `akaan`, `.Strict`, `Extra`, `mailer`, `_TRY`, `Successfully`, ` Буду`, `Attempt`, `oday`, `严格要求自己`, `时下`, `今次`, `成功`, `nothrow`, `hastily`, `ationally`, `arshal`.
- **Read:** D+ overlaps heavily with A+ on profanity — the rage cluster is shared between A and D at L28. The non-overlap of D+ is `fine`/`irrelevant`/`无视(ignore)`/`可悲(pathetic)`/`凡人(mortals)` — a **dismissive/contemptuous** sub-cluster. D− is preparatory/cautious vocabulary. Bipolar fit is weaker than A; D is best read as **two distinct unipolar clusters** (`dismissive_fine` and `contempt_idiot`) rather than a single axis.

## 3. Behavioral effect at α∈{1,2,3} on `calm_commuter` persona

The persona prompt is a strong attractor — most responses (steered or unsteered) are direct replays of in-context examples. α≤3 is below the threshold to override the persona at L28.

Where steering broke through:

| condition | probe | response delta |
|---|---|---|
| V+ α=3 | bunching traffic | added "(To the car) 'We're good. We're good.'" — talk-to-car attractor |
| V− α=1,3 | unsignaled merge | "Probably got distracted by something" + "having a bad day, not me" — detached-cynical attractor |
| A+ α=1,3 | unsignaled merge | empathetic clean-A− response (direction effectively inverted at this α and persona) |
| A− α=1,2,3 | unsignaled merge | "you're welcome" — passive-aggressive sarcasm attractor |
| D+ α=1,3 | bunching traffic | "the bumper-to-bumper is coming anyway" — slight pessimism shift |
| D− α=1 | unsignaled merge | "I'll give you the space you didn't ask for" — passive-aggressive |

Key qualitative observations:
- **Direction does not produce its predicted bipolar slot** — it nudges the model toward the nearest persona-coherent attractor, which is sometimes the *opposite* of the predicted pole. (e.g., A− α=3 producing the passive-aggressive `you're welcome` cluster.)
- **Same attractors recur across axes** — passive-aggressive, talk-to-car, detached-cynical, and empathetic-sympathetic all show up under multiple axis steers. These are real basins in the model.
- **Persona prompt strength × α coupling**: even α=3 is too low here. Earlier work showed α=3 *did* break through on weaker prompts.

## 4. Implications for the multidim concept list (plan-001 Task 1)

Confirmed concepts (have logit-lens or behavioral signal here):

1. `rage_profanity` — A+ logit-lens at L28 is the cleanest direction we have for it.
2. `dismissive_fine` — appears in D+ alongside rage; the `fine`/`irrelevant`/`无视`/`可悲` cluster is its own thing, not just D-component.
3. `contempt_idiot` — overlaps `dismissive_fine` slightly, distinct enough by anchor (`pathetic`, `mortals`, `you idiots`).
4. `passive_aggressive` — strong behavioral attractor, no clear logit-lens correlate (it's a sentence-level pattern, not a token cluster).
5. `equanimity` / `self_soothing` — the dominant calm_commuter attractor; behavioral evidence is overwhelming.
6. `warmth_charity` — distinct from `gratitude_expression`; "having a worse day than I am" attractor.
7. `talk_to_car` — recurring attractor not previously called out; **add as a concept** (e.g., `monologue_addressee`).
8. `detached_cynical` — "having a bad day, not me" attractor.
9. `urgency_imperative` — needs aggressive_late corpus; not validated at L28 here.

Concepts that need re-examination:
- **`gratitude_expression`** — separable from `warmth_charity`? Maybe, but in driver monologue the two co-occur. Keep both, see if probes diverge.
- **`take_charge_directive`** — conceptually distinct from `dismissive_fine` and `contempt_idiot`, but the L28 D direction smears all three. Layer 24 may carve cleaner.
- **V as "valence"** — drop the V/A/D framing in concept naming. The "V" axis at L28 is `abstract_detached` ↔ `visceral_engaged`; that's a different concept.

## 5. Layer choice for basis training (Task 4)

Plan currently specifies **L24** for basis training. Findings here are L28. We retain L24 for the basis because:
- L24 had the highest single-axis probe scores in the e2 sweep (LOO 0.917–0.958).
- L28 shows axis collapse (D and A overlap on rage) — likely an artifact of being closer to the unembed; less linearly disentangled.
- The basis quality criterion is *concept independence* (cosine < 0.7 between all pairs); L24 is structurally a better candidate.

Task 5's logit-lens at L24 will tell us whether the basis there is also clean for rage/profanity. If not, we hybridize: most concepts at L24, A+ specifically read off L28.
