# Tamil output: exact spoken amounts and choosing a reading in context

See [the current practical and experimental architecture](tamil_frontend_architecture.md)
for the full path from MuRIL to spoken text. This round corrects practical
number and date readings and tests a learned way to choose readings in context.
The earlier best of [155/192](tamil_mention_full_result.md) is on six
different authored construction families. The tables here do not update
that denominator or estimate listening accuracy.

## A correct internal amount could still be spoken incorrectly

For `ரூ. 2.125 கோடி` the practical parser retained 2.125, but its Tamil
reader said **இரண்டு புள்ளி ஒன்று இரண்டு கோடி ரூபாய்** (2.12 crore).
That drops ₹50,000. Similarly, 2.499 became the familiar 2.5 reading
**இரண்டரை**, and 1.999 could crash when rounding left no decimal digits
to pronounce. The shared coefficient formatter now keeps the significant
decimal digits represented by the parser, including interior zeros.
The first example is now **இரண்டு புள்ளி ஒன்று இரண்டு ஐந்து கோடி ரூபாய்**.
Ordinary rupee/paise parsing and exact half or quarter styles remain available.

We [decoded the words independently](../../../eval/experiments/pronunciation_editor/tamil_decimal_speech.py)
back to exact INR amounts. The 192 precision probes cross four integer
parts, twelve three- or four-place fractions, two currency layouts and two
scales. They are deliberately hard cases, not 192 independently sampled
replies. Direct reader and complete renderer with **supplied** money tags
gave identical counts:

| Tamil amount probes | Before | After |
|---|---:|---:|
| Precision cases, correct decoded amount | 0/192 (164 wrong values, 28 crashes) | **192/192** |
| Integers and common decimal controls | 96/96 | **96/96** |

The separate source-mined rupee comparison had only integers and two-place
decimals among its 28 conditions. This fix does not manufacture an improvement
on those earlier examples. The practical parser can still lose precision if
an input exceeds its floating-point representation. The word inverse has a
deliberately small vocabulary; it is evidence for this test, not a general
Tamil speech recognizer.
[Before](../../../outputs/retrieval_research/diagnostics/tamil_decimal_before_v1/report.json)
· [After](../../../outputs/retrieval_research/diagnostics/tamil_decimal_after_v1/report.json).

The independent WFST also disagreed with the reference on a Tamil contraction:
`3000` now yields **மூவாயிரம்**, and `3004` **மூவாயிரத்து நான்கு**.
The irregular thousands stem is fixed once, preserving the existing combining
rules. The formerly failing Tamil cardinal-reference suite passes.

## What the new selector learns

The [first protocol](../../../frontend/experiments/pronunciation_editor/TAMIL_READER_UNION.md)
compares against the live no-fallback MuRIL tagger → IndicXlit and MuRIL
reranking → practical readers. The opt-in layer offers complete rupee
readings from that existing parser and two choices on bare 3–5 digit
integers: digit by digit or as a quantity. A small logistic model trained
on 256 authored replies (512 integer targets) uses words in the same
clause; a matched model adds Tamil character fragments. Neither model
can see the digits, the target role or the other clause. It abstains below
the fixed confidence threshold. A proposed replacement must align to entire
renderer items. Already recognized, equivalent readings remain in place.
Other words retain the original frontend's spelling, punctuation and sandhi.

First, score the selector **with no credit for abstaining**. Every development
reply contains the same digits in two roles. Each row below gives
**correct / wrong / abstained** commitments on 192 sites per subset:

| Selector | Familiar cues, new frames | New inflections of familiar cues | Unseen cue heads |
|---|---:|---:|---:|
| Fixed lookup of complete training phrases | 192 / 0 / 0 | 0 / 0 / 192 | 0 / 0 / 192 |
| Learned words | 192 / 0 / 0 | 96 / 0 / 96 | 33 / 12 / 147 |
| Learned words and character fragments | 192 / 0 / 0 | **192 / 0 / 0** | 69 / **78** / 45 |

The last model gets both roles right in all 96 inflection replies, including
both orientations of all 48 swaps. On wholly new heads it gets both right in
none of 96 replies. This is evidence for inflection transfer and against
unrestricted use. It does not measure gains relative to MuRIL until the
complete output is scored. [Source-only choices](../../../outputs/retrieval_research/diagnostics/tamil_reader_selectivity_v1/report.json).

## When to leave the incumbent reading alone

We [froze a second comparison](../../../frontend/experiments/pronunciation_editor/TAMIL_READER_SUPPORT.md)
after seeing the 78 errors. A guard licenses a cue only if it is closer to a
known ID or count head from training than to either the other role or an
ordinary training word. If cues conflict or the phrase negates the role, it
abstains. This explicit noun-head assumption gets its own control.

| Separate 144-site stress check | Correct positive commitments /64 | Unlicensed commitments /80 |
|---|---:|---:|
| Original subword classifier | 56 | 64 |
| Head support alone | **44** | **0** |
| Require head support and classifier agreement | 36 | **0** |

All remaining positive sites above were abstentions; none was read as the
opposite role. The 80 controls use near-spelling non-cues, negations and
conflicting roles. Abstention is desirable there, but is not evidence of a
correct incumbent reading. On the *previously exposed* unseen-head subset
the guarded approaches rejected all 192 sites, avoiding 78 bad choices
but also passing up 69 right ones. The guard alone generalized better than
requiring classifier agreement on the fresh positive sites. Do not credit
that guard improvement to learning.

As an external morphology diagnostic, the guard accepted 5/10 noun tokens
whose UD Tamil-TTB lemma was a training role head. It also accepted 22/2,786
tokens with other lemmas (11/1,518 distinct form/lemma pairs). UD was used
only for this diagnostic; lemma membership is not a spoken-role label.
[Detailed scores and data attribution](../../../frontend/experiments/pronunciation_editor/TAMIL_READER_SUPPORT.md)
· [replayable report](../../../outputs/retrieval_research/diagnostics/tamil_reader_support_v1/report.json).

## Actual complete frontend on the cluster

Independent inference uses the real V2 MuRIL+CRF checkpoint, IndicXlit
with public MuRIL spelling reranking, and the practical regex readers.
The frozen comparison uses the pre-decimal-fix checkout, so it can isolate
the learned choice from the independent formatter correction. The exposed
natural packet has 28 target conditions across 27 distinct full replies;
the authored packet has 288 role replies and 24 separate unchanged-output
guards. A source offset must map back into the final plain text, and removing
temporary audit markers must recover that text exactly.

<!-- tamil-natural-result:start -->

Job **190708.cluster**, one A100, completed in **38 s**. All 27 full texts
rejoined exactly from their captured renderer items; three direct calls to
the public `speak` method matched, including spelling reranking. The
unchanged frontend provided a verifiable complete INR reading for **22/28**
target conditions; all five experimental policies produced byte-identical
whole replies. On validation the baseline already passed both the original
and one-digit mutation for **2/2 natural expressions**, in either notation.
The six unproved conditions belong to one training reply with two adjacent
amounts: a renderer item spans the next `ரூ.` marker. They are alignment
failures, not six known wrong values.
[Natural output and spans](../../../outputs/retrieval_research/runs/tamil_practical_money_smoke_01/out/frontend.jsonl)
· [scored output](../../../outputs/retrieval_research/diagnostics/tamil_money_actual_v1/report.json).

<!-- tamil-natural-result:end -->

<!-- tamil-authored-result:start -->

Job **190713.cluster**, one A100, exit 0 in 51 s. This is the actual
spoken-text output: both appearances of the same number must have a
source-faithful reading (identifier at one site, quantity at the other).
We accept equivalent Tamil or English readings and score both sites
together. Measures use 96 full replies per stratum.

| Complete-reply policy | Familiar | Inflected known heads | Unseen heads | Both correct /288 |
|---|---:|---:|---:|---:|
| Existing frontend, with or without the money-only addition | 18 | 8 | 8 | 34 (11.8%) |
| Fixed training phrases | 96 | 8 | 8 | 112 (38.9%) |
| Learned words | 96 | 76 | 22 | 194 (67.4%) |
| Learned words plus character fragments | 96 | 96 | 12 | **204 (70.8%)** |
| Noun-head rule, alone or requiring model agreement | 96 | 78 | 8 | 182 (63.2%) |
| Follow-up: remove the model's default bias | 96 | 96 | 23 | 215 (74.7%) |
| Follow-up: require posterior and word evidence to agree | 96 | 96 | 20 | **212 (73.6%)** |

The predeclared learned subword arm fixed 177 replies and regressed seven
versus the baseline (net +59.0 points; 95% interval +46.9 to +71.5,
resampling 48 cue/format cells). Versus fixed phrases it fixed 99 and
regressed seven; its 10-reply net advantage over learned words has a paired
interval crossing zero. The 212 result is a separately designed follow-up
to 204: 13 new passes and five regressions. The 215 alternative was less
selective in ambiguous stress examples. All 144 accompanying money facts
remained verified, and the seven original/follow-up head policies left all
24 separate guard replies unchanged. The 302 distinct proved opposite-role
outputs across the original comparisons are indexed in the case registry;
indeterminate readings were excluded.
[Seven-arm report, counts and intervals](../../../outputs/retrieval_research/diagnostics/tamil_reader_actual_v1/report.json)
· [extended evidence comparisons](../../../outputs/retrieval_research/diagnostics/tamil_role_policies_actual_v1/report.json)
· [case receipt](../../../outputs/retrieval_research/diagnostics/tamil_reader_actual_v1/proven_case_map.json).

<!-- tamil-authored-result:end -->

## Why the classifier was guessing “identifier,” and what changed

We scanned all 361 previously exposed Tamil-English validation replies,
deduplicated by original text. The raw-text chunker offers a 3–5 digit
integer in 69 replies (104 sites). Without a guard, the trained subword
model selected ID at 91 of these sites and quantity at two. Four of seven
explicit year contexts were assigned ID. There is no human gold reading
for the other sites. The noun-head guard committed only once; the fixed
complete training phrases never matched. On the separate 1,413 training
replies the same chunker offered 216 sites, including 30 explicit years.
[Coverage by split and policy](../../../outputs/retrieval_research/diagnostics/tamil_reader_natural_reach_v1/report.json).

The subword model has learned a quantity-logit intercept of −1.231. With
no recognized features, this alone gives it about 77% confidence in ID,
above its 70% cutoff. We kept every fitted weight and compared the original
posterior, the score supplied by the words alone (subtract the intercept),
and a policy requiring both to agree. A rejected edit preserves the original
frontend. This is a small inference change to the learned editor, not another
trained backbone or a change to the default MuRIL path.

| Source-level check | Original subword | Words' evidence alone | Require agreement | Noun-head rule alone |
|---|---:|---:|---:|---:|
| Fresh, clear ID or quantity: correct choices /48 | 48 | 48 | **48** | 48 |
| Fresh, neutral Latin/Tamil clauses: unsupported choices /48 | 48 | 0 | **0** | 0 |
| Previous hard negatives: unsupported choices /80 | 64 | 68 | **52** | **0** |
| Previously exposed 576 role sites: correct / wrong / abstain | 453 / 78 / 45 | 432 / 24 / 120 | **417 / 21 / 138** | 336 / 0 / 240 |
| Natural validation: ID choices /104 eligible numbers | 91 | 5 | **5** | 1 |
| Natural validation: ID choices /7 explicit calendar years | 4 | 1 | **1** | 0 |

On the original familiar and inflected subsets the agreement model still got
all 384 sites right. All 21 remaining opposite-role choices were on unseen
head nouns. The new four-way controls use the same 24 fresh digit strings in
ID, quantity and two uninformative contexts, so recognizing a particular
number cannot explain success. The noun-head rule ties on these fresh simple
controls and remains more selective on complex negatives. No arm has
demonstrated unrestricted Tamil generalization.
[Frozen protocol](../../../frontend/experiments/pronunciation_editor/TAMIL_CONTEXT_EVIDENCE.md)
· [paired inputs and full counts](../../../outputs/retrieval_research/diagnostics/tamil_evidence_selector_v1/report.json).

## What actually changed on natural text

**Money and punctuation.** On 190716.cluster (one A100, 52 s), the corrected
practical frontend read all 315 raw inputs. Against the earlier independent
GPU pass, all 27 natural replies had identical MuRIL word labels. Five full
outputs changed, each by exactly the missing space in place of the synthetic
period: `ரூபாய்.நான்கரை` became `ரூபாய் நான்கரை`. We could then prove
**28/28** placements and amounts, up from **22/28**, with no lost proof.
These five variants stem from a single adjacent-amount corpus reply.
The two independent validation expressions were already correct.

For all 288 authored amounts the corrected local renderer reproduced the
actual GPU strings byte for byte on the same predicted tags. Replaying the
old renderer on those tags gave 164 wrong numerical values and 28 crashes
on 192 precision cases; the corrected full frontend produced **192/192**
independently decoded correct amounts. All **96/96** ordinary controls
retained their exact earlier text. No hand-supplied tags were needed in this
comparison. [Raw-source repair report](../../../outputs/retrieval_research/diagnostics/tamil_repair_actual_v1/report.json).
A separate [digit-script counterfactual](../../../outputs/retrieval_research/diagnostics/tamil_native_digit_replay_v1/report.json)
replaced ASCII digits with their Tamil equivalents (e.g. `2.125` → `௨.௧௨௫`).
With the *original* GPU tags held fixed, all 192 precision and 96 regular
replies retained identical complete spoken text and the exact decoded INR.
This checks numeric rendering, not tagger accuracy on native-digit input.


**Integer roles.** Job 190720.cluster (one A100, 34 s) covered all 69
validation replies with integer proposals, representing every one of the
104 offered sites in 361 unique raw replies. The money-only arm is the
matched control for these edits. The unguarded model actually replaced 61
number spans in 45 replies, including four identifiable calendar years.
Requiring evidence beyond the intercept reduced that to three replacements
in two replies, one an explicit calendar year. The three remaining words
were `2019` before August and `1995` / `2004` before an edition acronym.
The incumbent marked all three as DATE and spoke them as whole years. Its
noun-head-supported competitor left all 69 full texts unchanged. The only
guarded source proposal was the last group of a spaced postal code; the
incumbent reading was already equivalent, so declining edits inside 3+3
and 5+5 digit groups prevents the proposal **but changes no full natural
text** here. Natural neutrality does not establish accuracy on all numbers.
[Full natural policy decisions](../../../outputs/retrieval_research/diagnostics/tamil_natural_policies_actual_v1/report.json).

## A date should keep its noun, and a year can also be an ID

The default frontend said `அக்டோபர் இருபத்திரண்டாம் தேதி தேதி` for a real
October 22 date whose source contained just one `தேதி`. The tagger placed
the year, month and ordinal in one span but the explicit date noun outside
it; the router split the span into a standalone year and month/day, then
the date reader generated a second noun. The repair links the written noun
to the final ordinal date which actually needs it. For inflected forms,
such as `தேதியில்`, it attaches the written ending. It does not collapse
arbitrary repeated words.

GPU job **190741.cluster**, one A100, 38 s, read 217 raw replies. Comparing
the same 69 natural replies across independent GPU runs, every word label
was identical. Exactly one full output changed: the repeated date word
was spoken once. A separate replay using the original observed spellings
agrees on all 69 output strings. All 148 authored GPU outputs reproduced
byte-for-byte from the same inferred labels.

| Controlled whole replies | Before | After | What was checked |
|---|---:|---:|---|
| Dates: exact predeclared full wording | 9/96 | **66/96** | No regression; all 57 synthetic duplicates removed |
| Dates: either Tamil ordinal, exact surrounding reply | 39/96 | **96/96** | Later equivalence audit; case ending, day, month, year, punctuation and surrounding words retained |
| Real sentence break or deliberately repeated written noun: exact wording | 4/16 | 8/16 | Some acceptable formulations differ from the single reference |
| Same controls, limited equivalent full forms | 12/16 | **16/16** | Every source-written noun retained; the unexpressed noun in a preceding ordinal-only sentence is optional |

Of the 30 corrected date outputs that did not match the original single
reference, 28 used `ஐந்தாவது` for `ஐந்தாம்` (fifth) and two used
`இருபத்திரண்டாவது` for `இருபத்திரண்டாம்` (twenty-second). These alternatives
encode the same ordinal. The alternate count is explicitly post hoc; it
does not replace the original metric or establish a listener preference.

**The learned editor.** Before changing an existing standalone DATE reading
to digits, a new experimental variant requires same-clause identifier
support if the number is 1900–2099. It retained **212/288** on the earlier
double-role task, and declined the three unsupported year replacements
on the 69 natural replies. A blanket veto is a necessary control: real
identifiers can also have year-shaped digits.

| Twelve new digit strings, each used in all three contexts | Explicit ID /12 | Quantity /12 | Calendar year /12 | Total /36 |
|---|---:|---:|---:|---:|
| Existing practical frontend | 4 | 12 | 12 | 28 |
| Evidence-agreement editor before date protection | 12 | 12 | 0 | 24 |
| Refuse all overrides of a parsed year | 10 | 12 | 12 | 34 |
| Allow an override when the clause supports ID | **12** | **12** | **12** | **36** |

This is a learned role choice with an explicit rule about when its evidence
can override the incumbent. Two cases distinguish it from the blanket veto.
The 36 examples use three controlled frames; they do not estimate accuracy
on unusual Tamil idioms or audio.
[Preregistered protocol](../../../frontend/experiments/pronunciation_editor/TAMIL_CALENDAR_HANDOFF.md)
· [actual GPU repairs and role results](../../../outputs/retrieval_research/diagnostics/tamil_calendar_actual_v1/report.json)
· [accepted full-form audit](../../../outputs/retrieval_research/diagnostics/tamil_calendar_variants_v1/report.json).

## Does the editor already know how to speak these numbers?

To isolate the source of the remaining errors, we supplied the known ID or
quantity role to the editor and left its span proposals, practical output,
equivalence checks and date safeguards unchanged. On the new cue-word bank
from practical job 190757, the editor retained 60 correct readings and replaced
the other 36. The expected number was then spoken in **96/96** replies (48 IDs,
48 quantities). On the older double-role bank from job 190713, both readings
were right in **288/288** replies: 322 of the 576 occurrences kept the existing
reading and 254 used a replacement. There were no blocked edits in either bank.

This is a diagnostic with the answer supplied, **not model accuracy**. It
means that, on these two authored banks, a better source role decision is
sufficient to realize the correct numeric reading; expanding the Tamil number
grammar would not close this gap. It does not establish that all constructs
in natural replies are reachable. [Exact counts and provenance](../../../outputs/retrieval_research/diagnostics/tamil_context_executor_check_v1/report.json).

## What the frozen MuRIL context actually improves

On 96 authored replies with new cue words, the final state at the masked
number gave **90/96** correct numeric readings in the complete output:
**42/48 identifiers and 48/48 quantities**, vs **26/48 and 34/48** for
the practical frontend. Against the earlier guarded character editor it
fixed 28 replies and regressed on four (66 → 90); against the practical
frontend it fixed 30 and regressed on none. For example, the frontend
read `03115` in `பதிவில் 03115 என்பது அச்சிட்ட பக்கங்கள்.` as “zero three
one one five.” The new selector uses the count of printed pages and
outputs **மூவாயிரத்து நூற்றுப் பதினைந்து** (3,115). All four substitutions
passed in 21/24 distinct wordings, up from 7 with the guarded character
editor. The remaining six misses were nonzero-prefixed file-index or
ticket-serial identifiers. Retaining the extra agreement test reduced
the contextual score to 83/96.

Keeping the same training records and head but using input embeddings
without contextualization gave 76/96; averaging the final states of the
context words gave 87/96. On the older paired-role test the masked head
reached **266/288** vs **212/288** for the guarded character editor. All
54 additional successes were in the unfamiliar-head stratum (20 → 74/96);
both methods kept 96/96 familiar and 96/96 inflected replies. All 144
accompanying amounts remained proved. Seven of eight new cue heads shared
no exact MuRIL wordpiece with any word in these task-training windows;
the ticket serial-number head did. This says nothing about what appeared
in MuRIL pretraining.

There are only four independent lexical pairs, each reused in three
frames and four numerical siblings. Against the guarded character model,
the net changes per pair (out of 24) were **+5, +10, 0, +9**. These small
groups are more informative than treating the 96 replies as independent.
An independent CPU extraction of all 451 contexts, followed by refitting
each of the three heads, reproduced **every** confidence and agreement
decision from the cluster. The largest absolute feature difference was
`2.01 × 10⁻⁷` or less. [All arms and receipts](tamil_contextual_role_probe.md)
· [device check](../../../outputs/retrieval_research/diagnostics/tamil_context_cpu_validation_v1/cross_device.json).

**Why this is not the default.** The masked head made 24 integer edits
in 16 of 69 eligible natural replies; these changes have no comprehensive
quality labels. On the explicitly unlicensed source controls it nevertheless
chose roles for **76/80** hard contexts (all 16 contradictory statements,
28/32 negations and all 32 lookalike terms) and **42/48** ordinary neutral
ones. Those are source choices, not necessarily audible changes. Requiring
empty-input agreement still left **64/80** and **30/48** unsupported
choices. A binary head trained on positives alone does not learn when
neither reading is licensed. The next learned comparison should train an
explicit keep-existing decision on disjoint neutral, negated, ambiguous
and already-typed examples; hold the contextual representation fixed,
and evaluate both errors and coverage on fresh wording.

**A small natural check with a known answer.** Among the 104 natural
integer sites, three printed a telephone mnemonic followed by its exact
keypad digits: two `TIPS (8477)` and one `TALK (8255)`. We selected
the construction from previously exposed source text, then checked the
actual final speech-model input. The practical frontend and every
experimental selector spoke **all three as quantities**. On two replies
the number shared an item with the phoneword; digits still present in
that item were converted to a cardinal in the final rendering pass. On
the third the number was its own cardinal item. The matched keypad
identity proves the intended role without a model judge. These are two
distinct mnemonics, not a natural accuracy estimate. A source-verified
telephone-group reader is a precise practical follow-up; an ordinary
parenthesized quantity must remain unaffected.
[Cases and measured output](../../../outputs/retrieval_research/diagnostics/tamil_context_natural_alias_v1/report.json).

## Material for a future listening check

The [blinded Part 2 input CSV](../../../outputs/retrieval_research/diagnostics/tamil_listening_text_v1/blind_tts_inputs.csv)
contains 20 complete texts in ten randomized pairs. Four practical pairs
cover the real rupee boundary, real duplicate date noun, and two high-precision
values; two are matched year/identifier operations. Two compare factually
equivalent Tamil ordinal styles, and two are identical-text controls.
The [private scoring key](../../../outputs/retrieval_research/diagnostics/tamil_listening_text_v1/private_key.json)
is separate. Keep the voice and synthesis settings the same within each
pair, randomize listening order, and score factual content separately from
the preference for pace, phrasing or the ordinal. These are prepared texts,
not generated clips, listener judgments, or improvements in acoustic quality.
