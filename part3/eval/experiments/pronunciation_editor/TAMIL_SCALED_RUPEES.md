# Can the practical reader supply independently checkable Tamil money edits?

The learned word-boundary model better matched the teacher's boundaries, but
the present experimental grammar could execute very few of those spans.
Before fitting another model, test whether a reader already in Part 3 could
supply missing candidates. This is a **coverage** test: no model is fitted,
no output-string reference is used, and there is no quality or listening score.

Use only the pinned retrieval `pilot_v1/train.jsonl` and already exposed
`validation.jsonl`, keeping splits separate. Deduplicate raw Tamil-English
replies by verified original SHA; never use archived span, class, reading
language or candidate to find a fact. A training-only inventory found native
rupee abbreviations and scale words. Small artificial smoke examples suggested
the practical parser can already read them. No counts for this validation
subgroup have been inspected when fixing the comparison.

Extract a deliberately narrow **local amount**: explicit native `ரூ`
(optional period), one unsigned ASCII mantissa, and a complete standalone
`கோடி` or `லட்சம்`. A decimal and well-formed Indian or international comma
groups are allowed. Exclude attached inflections or codes, signed forms,
ranges, per-unit continuations and visibly compound numbers. The fact is INR
and exactly the printed mantissa times 10,000,000 or 100,000. Calculate this
with rational arithmetic independent of both readers. It establishes the
local expression's written meaning, not every aspect of its surrounding
sentence or how a native speaker would say it.

For each eligible source, cross (original abbreviation / replace it with
`₹`) with (original amount / change exactly its last digit: add one unless
it is nine, in which case subtract one). Keep decimal places, separators,
scale and every character outside the local expression unchanged. A pair
is successful only if **both** complete groups have the correct, different
amount and same currency, and the implementation can splice a Tamil reading
without altering any surrounding characters. Do not count the four variants
as independent naturally occurring examples.

Compare the unchanged experimental chunker plus narrow legal-edit grammar,
the **same source-only chunks** routed to the existing practical `AMT` parser,
and the same parser given the correct bounds (detector upper bound). For
source-chunk arms require the exact two character offsets, not overlap, and
an independently correct whole typed fact. Trace mismatched or absent
records; report counts for each original source and condition, including if
validation yields few or no eligible records. This comparison does not run
the deployed MuRIL tagger or measure a trained selection policy. A win only
justifies including the practical reader in a future executable candidate
set; it cannot establish gains on arbitrary amounts or other Tamil facts.

Run from the nested repo root into a fresh directory:

```bash
.venv/bin/python -m eval.experiments.pronunciation_editor.tamil_scaled_rupees \
  --source-dir dataset_generation/data/retrieval_research/out/pilot_v1 \
  --out outputs/retrieval_research/diagnostics/tamil_scaled_rupees_v1
```
