# How Part 3 currently produces Tamil output

MuRIL is still in use. The practical frontend is a hybrid: learned models
identify spans, choose their reading language and help spell words; explicit
readers turn facts into spoken words. The experimental editor adds one
learned decision: whether the same digits should be read as an identifier
or as a quantity in this particular clause. The strongest tested editor
learns that choice from the MuRIL representation of a hidden number. It
can also decline to edit, but currently does so too rarely.
The Part 2 synthesizer receives the final text. None of the scores below
measures the resulting voice, pauses or naturalness.

```mermaid
flowchart TD
    A[Written Tamil or Tamil–English reply] --> B[MuRIL V2 + CRF: word spans and reading language]
    B --> C[Map words to source tokens; route to fact readers]
    C --> D[Parse amounts, dates, IDs and other facts; render spoken forms]
    C --> X[IndicXlit candidates; MuRIL MLM selects spelling in context]
    X --> P[Join items; retain punctuation and apply Tamil sandhi]
    D --> P
    P --> T[Practical output to Part 2]
    P -. Optional traced items with source offsets .-> E[Experimental editor]
    A --> F[Propose complete currency groups and bare integers]
    F --> E
    F --> M[Mask the numeral; frozen MuRIL encodes its local clause]
    M --> R[Trained ID or quantity selector with confidence threshold]
    R --> E
    E --> G[Keep the practical reading or replace complete items]
    G --> H[Experimental output to Part 2]
```

**The practical path.** The [frontend builder](../../../frontend/regex_based/pipeline.py)
loads the project’s task-trained MuRIL+CRF tagger, IndicXlit and the public
MuRIL masked-language model used to rerank spelling candidates. The
[router](../../../frontend/regex_based/route.py) aligns the tagger's whitespace
words to finer tokens and can split one predicted span into multiple facts.
A reader converts an input to structured fields, such as INR, coefficient
and scale, or year, month and day. It then selects an allowed spoken form.
The [renderer](../../../frontend/regex_based/render.py) joins facts and words,
preserving punctuation, word attachments and Tamil sandhi. The GPU
comparisons used the actual model checkpoints, default speaking settings
and no LLM fallback.

Two bugs illustrate why both parsing and final text matter. The parser knew
that `ரூ. 2.125 கோடி` meant 2.125 crore, yet the old number reader said 2.12
crore. The shared decimal formatter now preserves the final 5. A second
repair keeps the following `ரூ.` with its own adjacent scaled amount
instead of pronouncing its abbreviation dot as a full stop. For ordinal
dates, a final date item can now share its noun with a following written
`தேதி` or attach the written case ending, as in `தேதியில்`. Source-written
repetitions and actual sentence boundaries remain eligible to be spoken.

**The experimental path.** The practical system can return each emitted
item, its reading type and its half-open source character offsets. Rejoining
the items must reproduce the ordinary full reply. The opt-in
[editor](../../../frontend/experiments/pronunciation_editor/tamil_reader_union.py)
proposes complete source groups from the rule chunker. For a scaled rupee
amount, it verifies the amount against that source using exact rational
arithmetic and offers the existing practical reading. For a bare 3–5 digit
integer it offers two operations: preserve every digit in sequence (including
leading zeroes), or read its value as a cardinal quantity.

The [selector](../../../frontend/experiments/pronunciation_editor/tamil_reader_fit.py)
was fitted on 256 authored replies: 256 identifier targets and 256 quantities.
A regularized logistic model sees up to five words on either side within
the clause. The word version has 92 features; the stronger inflection
version adds Tamil character fragments of length 3–5 (607 features total).
The digits, other clause and correct role are not inputs. The initial
classifier commits at 70% posterior confidence. The evidence-agreement
variant also requires 70% support for the same role after removing its
learned intercept. With no recognized features, its decision is now to
leave the original speech alone.

The source window must cover entire practical output items before a change
is allowed. Equivalent Tamil or English words remain as spoken. Matched
3+3 or 5+5 digit blocks can veto an edit to just one block. For a four-digit
1900–2099 number already parsed and rendered as a year, the
calendar-aware variant also requires support from an explicit identifier
head in the clause before switching to digit-by-digit speech. This allows
a number such as 2019 to be a code when the source actually says “record
number.” These constraints are explicit checks; the classifier weights
and the MuRIL tagger are the learned parts. None of these editor variants
has replaced the default practical path.

**The contextual editor.** Instead of the learned word/character features,
the [new selector](../../../eval/experiments/pronunciation_editor/tamil_context_report.py)
can use the same public MuRIL weights that are available for spelling.
This is a separate encoder pass over a different input, not a reuse of
the spelling score or the task-trained tagger state. Replace the target
digits with one `[MASK]`; take up to five words on each side in the same
clause. Use the final 768-dimensional state at the mask, standardize it
with training statistics, and fit a regularized logistic head to the
same 512 balanced ID/count labels. The encoder weights stay fixed.
A quantity probability of at least 0.70 selects the cardinal reading;
at most 0.30 selects individual digits; otherwise keep the existing
reading. A second version also requires that choice after subtracting
the logit of an empty masked clause. Both retain the same complete-span,
equivalent-reading, grouped-digit and year checks described above.

On the fresh comparison with eight new cue heads, the contextual mask
version verified the numeric reading in **90/96** complete replies, vs
60 for the practical frontend, 66 for the guarded character model, and
76 when the new head saw only uncontextualized input embeddings. On
the older double-role test the same version reached **266/288**. It also
made unsupported source choices on **76/80** hard negatives and **42/48**
neutral controls. This tradeoff is why it is a research option, not the
default frontend. See the [matched comparison](tamil_contextual_role_probe.md)
and the [failure analysis](tamil_whole_reply_readers.md#what-the-frozen-muril-context-actually-improves).

On the subsequent [1,000-sentence test](tamil_1000_sentence_comparison.md),
the unchanged contextual head passed **843/1,000**, vs 673 practical and
728 guarded character. It handled 80/100 sentences requiring both an ID
and a cardinal, but changed 39/200 ambiguous sentences and was less
reliable on standalone IDs than the character editor. The primary total
includes the keep requirement and 100 verified amounts/years, not just
role choices. These results support testing an explicit learn-to-keep
decision before making this editor the default.

**What the comparisons establish.** On 288 authored replies where the
same digits have both roles, both appearances were verified in 34 practical
outputs, 112 using fixed phrases, 194 using learned words, 204 using learned
words and character fragments, and 212 using the evidence-agreement variant.
For that last variant, 96/96 familiar and 96/96 inflected replies passed,
compared with only 20/96 using wholly unseen cue heads. Removing the
intercept without requiring agreement scored 215, but made more unlicensed
edits on harder negative controls. On the 69 eligible natural replies,
the calendar-aware variant kept the practical text every time. This demonstrates
useful generalization across inflections and a reason to abstain on other
inputs; it is not a Tamil-wide accuracy number.

For exact counts, paired comparisons, failed cases and actual checkpoint
receipts, see [the measured results](tamil_whole_reply_readers.md) and
[the calendar handoff study](../../../frontend/experiments/pronunciation_editor/TAMIL_CALENDAR_HANDOFF.md).
The [earlier full architecture and results](part3_research_checkpoint_2026_11_18.md)
cover the Sarvam executor and learned pointer studies; they are separate
experiments with different data and denominators.

**Relationship to prior work.** [Sproat and Jaitly (2016)](https://arxiv.org/abs/1611.00068)
identified the risk of neural text normalizers that read a number fluently
but incorrectly. That motivates auditing the numerical value *after*
rendering. [Zhao et al. (2021)](https://proceedings.mlr.press/v139/zhao21c.html)
used content-free inputs to measure answer bias in few-shot language models.
Here the empty-input score is directly observable as a logistic intercept.
Subtracting it is not a novelty claim; the specific result is the measured
tradeoff when conditional edits, typed practical readings and source
boundaries are combined in this Tamil frontend.
