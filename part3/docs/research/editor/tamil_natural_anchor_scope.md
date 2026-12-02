# From authored Tamil role contrasts to real reply spans

The [mention-pointer experiment](tamil_role_mention_pointer.md) asks which of
two field names governs a number. None of the **361 distinct raw Tamil-English
validation replies** had either fixed field name. Switching from hard-coded
field names to a detector that can locate the numeral in ordinary text is
therefore necessary to reach this corpus. This report measures *candidate
coverage*, not accuracy or naturalness.

**Material for the first coverage comparison.** Only the previously exposed retrieval `pilot_v1/validation.jsonl`
was opened (SHA-256 `927639bb742cfd4599d5356c96adac5970469286699b0555b38ad803af639bbb`).
It contains 600 archived spans in 564 distinct raw replies; 383 span contexts
in 361 replies are Tamil-English. Some spans in this pair carry an English
reading language; 196 are labelled Tamil. The underlying corpus was selected
using teacher tags. Its span boundaries are a reference for overlap, not a
native listener's verified minimal fact span. No fitting or selection of a
spoken reading occurred, and no test or confirmation material was opened.

**What we compared.** The whole-reply version invokes the existing one-number
grammar, then counts candidates inside the annotated target. The supplied span
version gives the same grammar only the text between the archived target's
boundaries, mapping all non-COPY candidate offsets back to the raw reply.
The independent *detected* variant instead calls the project's existing rule
chunker on the entire raw string, **without the archived target**, and supplies
each predicted chunk to that grammar. It keeps only plans covering the
complete predicted chunk, so it cannot choose the bare `2.5` quantity plan
when the chunk is `₹2.5 cr`. The fixed reading-language input is shared.
No language tagger has been evaluated in this comparison.

| Raw Tamil-English validation, 383 annotated spans | Any candidate group inside reference | A candidate covers the reference exactly | Both ID and quantity choices available inside |
|---|---:|---:|---:|
| Parse the whole reply | 51 | 11 | 42 |
| Supply the archived span boundaries | 180 | 32 | 159 |
| Detect chunks from source; require complete predicted chunks | 277 | 23 | 226 |

The detected system can have **higher inside coverage and lower exact
coverage**: it can split a long or compound archived span into small chunks
such as its digit components. It proposed multiple complete chunks inside
**73/383** references. Such proposals do not demonstrate that a date, ID or
amount would be spoken correctly. Conversely, punctuation next to a complete
fact can make strict character equality too pessimistic.

We separately repeated boundary matching while ignoring *only* whitespace
and a fixed set of punctuation at the two outer edges. We did not remove
internal decimal points, signs, slash-separated date syntax, currency symbols
or a percent sign. This secondary diagnostic was added after seeing the strict
count. It raises complete matches from **23 to 60/383**. On another
**217/383**, at least one detected group falls inside but still does not match
the reference even after trimming. Among the 196 spans labelled for Tamil
reading, the corresponding counts are **155** with an inside candidate,
**2** strict matches and **9** ignoring outer punctuation.

**Implication.** Selecting the right operation on a pre-isolated number is only
one problem. First recover the **whole fact group** in a mixed-language reply:
the currency and scale, every component of a date or ID, and relevant suffixes.
Train that grouping on independent training replies and test it against the
existing tagger and rule chunker on fresh sources. The full reply should remain
available to the role selector after the group is marked. The permissive
inside metric is suitable for diagnosis; exact/accepted group recall and the
executed fact are needed before reporting a practical gain.

The deployed Part 3 frontend **already** uses MuRIL to tag spans and existing
readers to expand them. Reusing its spans would be integration work, not a
new contribution. The research comparison would freeze that ordinary pipeline,
give a learned scorer alternative source boundaries around the *same* predicted
numeral, and test whether it can select the complete fact and its correct
reading while preserving adjacent facts. Include the unchanged production
prediction and the same source proposals ranked by fixed rules. In particular,
do not count predicting the numeral alone as recovering its currency or scale.

The [candidate implementation](../../../frontend/experiments/pronunciation_editor/anchored_candidates.py)
is research-only. A Tamil two-number test verifies that reading a money group
preserves the neighbouring leading-zero ID, and reading that ID leaves the
amount intact. No production weights or renderer settings were changed.
Full counts: [source lexical gate](../../../outputs/retrieval_research/diagnostics/role_mention_natural_scope_v1/report.json),
[supplied boundaries](../../../outputs/retrieval_research/diagnostics/role_anchor_scope_v1/report.json),
[detected chunks](../../../outputs/retrieval_research/diagnostics/role_detected_anchor_v1/report.json),
and [outer punctuation diagnostic](../../../outputs/retrieval_research/diagnostics/role_detected_anchor_marks_v1/report.json).

## A learned boundary predictor on natural training text

We next supplied only the first digit-bearing **word** of each target. We
trained two small pairs of logistic heads to predict how many words belong
to the left and right of it. One sees script, spelling shape, case and
punctuation around the anchor; the other also sees the neighbouring words
with exact numbers anonymized. Neither sees the annotated boundaries,
class, reading, or source ID as features. Training used 2,400 spans in the
**separate training file** (1,530 Tamil-English, 870 Hindi-English); all
training and validation reply hashes and IDs were checked for disjointness.
See the [fixed protocol](../../../frontend/experiments/pronunciation_editor/ANCHOR_BOUNDARY_BASELINE.md).

| Whole-word span match | Tamil-English /383 | Tamil reading language /196 | Hindi-English /217 | All /600 |
|---|---:|---:|---:|---:|
| Just the supplied word | 245 | 105 | 108 | 353 |
| Most frequent extensions from training | 245 | 105 | 50 | 295 |
| Learned shapes and positions | 280 | 150 | 133 | 413 |
| Learned shapes and neighbouring words | **295** | **157** | **160** | **455** |

On Tamil-English, the lexical model improved annotated boundary agreement
from **64.0% to 77.0%** against the one-word baseline: **79 fixed, 29
regressed**, +13.05 points (95% paired reply-bootstrap interval **+7.81
to +18.25** points). Against the equally trained shape model, it fixed
**17** and regressed **2**, +3.92 points (**+1.81 to +6.19**). All three
lexical abstentions count as misses. A NumPy check reloaded both saved pairs of
weight matrices and independently reconstructed all 2,400 scored decisions
across the four policies.

**The better boundary predictor is not yet a better editor.** Requiring an
exact boundary **and** a non-COPY legal plan that spans its entire archived
surface (including punctuation), the one-word baseline reaches **32/383**;
the lexical model reaches only **17/383**. With perfect supplied boundaries
the same grammar can cover only **32/383**. The training signal rewards
agreement with the tagger-derived spans, many of which the present grammar
cannot execute as a single fact. The supplied first digit word also bypasses
anchor detection. Do not combine 77.0% with the six-construction text accuracy
or report it as correct speech. The next useful target is a **complete,
executable group** with an independently accepted fact, compared against the
existing frontend; silver boundary agreement by itself is insufficient.

[Saved fits and paired intervals](../../../outputs/retrieval_research/diagnostics/tamil_learned_boundary_v1/report.json)
and [independent checkpoint and grammar replay](../../../outputs/retrieval_research/diagnostics/tamil_learned_boundary_v1/independent_audit_v1.json).

## Which complete facts can the practical reader already supply?

We checked a local money expression whose value can be established without
the teacher's span or a model judge: the Tamil rupee abbreviation `ரூ` or
`ரூ.`, a printed number, and the separate word for crore or lakh. For example,
`ரூ. 2.5 கோடி` is INR 25,000,000. The [protocol](../../../eval/experiments/pronunciation_editor/TAMIL_SCALED_RUPEES.md)
was frozen before this validation comparison. Source groups were recovered
from the raw replies, with conservative exclusions for inflections, compound
numbers and ranges. For each expression we changed the last digit and also
repeated the pair substituting only `₹` for the native abbreviation. An edit
had to cover the complete group, instantiate the correct rational INR amount,
and leave every character outside the group unchanged. There was no single
required speaking style.

| Reader, native abbreviation | Train: original **and** changed | Validation: original **and** changed |
|---|---:|---:|
| Experimental editor on its detected chunks | 0/5 | 0/2 |
| Existing practical money reader on the **same** detected chunks | 5/5 | 2/2 |
| Practical money reader given the exact source bounds | 5/5 | 2/2 |

Changing **only the currency marker** to `₹` brought the experimental
editor to 5/5 and 2/2 too. The sources were sparse: five qualifying local
expressions in four of 1,413 training replies, and two in two of 361
validation replies. These are seven originals, not 28 independent examples.
A separate decimal-arithmetic replay verified the 28 source variants, 84
policy decisions and 70 emitted typed readings; no emitted record changed
the wrong amount or surrounding text. Missing editor proposals are abstentions.

This identifies a practical baseline for the next learned comparison: **offer
the already working reader's complete fact to the selector**, keeping the
existing MuRIL-plus-reader pipeline as its own baseline. On these expressions
the source chunker already found the complete group; adding a new boundary
model would not supply the missing currency interpretation. We have not yet
run the deployed tagger on this contrast or evaluated general Tamil money
accuracy, fluency, or native preference.

[Counts and split sizes](../../../outputs/retrieval_research/diagnostics/tamil_scaled_rupees_v1/report.json)
· [source and execution replay](../../../outputs/retrieval_research/diagnostics/tamil_scaled_rupees_v1/independent_source_replay_v1.json).
