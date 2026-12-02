# Tag schema v5: prompt v5a and the v16 leaves

**What is current.** Section 1: the 15 leaf classes. They are the leaves of schema v7 (`docs/components/tags_v7.md`), of the final tagger's v16 output
labels, and so of what the span renderer and the planner read. Section 4 (what the renderer decides) and the `TO14` mapping in section 5 are current too.
**What is history.** The v5a labelling prompt is the training-data prompt of the v5 sprint and of `gemma_v1_rule16`; the final tagger was labelled with
prompt v7a, which builds on it (`dataset_generation/data/final_v7/prompt.py`). Sections 2, 3 and the v3e -> v16 rule in section 5 describe the sprint's
trainer, which is discontinued (`tagger/experiments/two_level/`).

The 14 `TAGGER_CLASSES` (`docs/components/tags.md`) stay untouched in `shared/semiotic.py`. Every class below names the reader that consumes it.

## 1. Leaf classes (what Gemma labels, prompt v5a `dataset_generation/data/tagging_v5/prompt.py`)

Sixteen tags (15 leaves + PLAIN) and one spoken language (`hi`, `en`, `ta`) per whitespace token. A span = consecutive tokens with the same tag and lang.

| family | class | change vs the 14 classes | reader |
|---|---|---|---|
| NUM | MONEY, MEASURE, DATETIME, CARDINAL, ORDINAL, FRACTION | definitions moved to the eval gold (v4a) | the renderer's rule book, `frontend/renderer/rules/` |
| NUM | RANGE | the joining word is INSIDE the span (v4a) | `frontend/renderer/rules/common/RANGE.star` |
| NUM | **SCORE** (new) | scores, ratios, x-by-y, dose patterns (`3-1`, `178/6`, `4.9/10`, `1-0-1`) were RANGE | `frontend/renderer/rules/common/SCORE.star` |
| CODE | PHONE, EMAIL, ID, LETTERS | short dial codes are PHONE; station codes and unseen acronyms are LETTERS (v4a) | as before |
| ABBR | **TITLE** (was ABBREVIATION) | title before a name | the TITLE rule |
| ABBR | **SHORT** (new) | written short form spoken in full (`Opp.`, `A/c`, `Govt.`, `asap`, `FY`): was PLAIN or LETTERS | short-form expansion (`frontend/common/short_forms.py`) |
| NAME | NAME | unchanged | name transliteration |
| none | PLAIN | unchanged | words |

Language rules are v4a's (number facts: native cue, then English clock cue, then neighbouring words; codes en; SHORT in the language of its full form). v7 restates them in `docs/components/tags_v7.md`.

## 2. Two levels (the sprint trainer)

**Root** (what a root tagger predicts): `NUM`, `CODE`, `ABBR`, `NAME` + plain words per language. **Sub** = the leaf class inside the
family. The sprint trainer (`tagger/experiments/two_level/train.py --scheme two`) puts a root CRF and a 16-way sub head (masked to the
root's family at decode) on one MuRIL. A root span takes the family member with the highest summed sub-logit over its tokens. Adjacent spans
of different leaf classes in one family get their own `B-`, so the projection back to v16 is lossless. The final tagger keeps this shape and
adds context subheads (`docs/components/tags_v7.md`).

## 3. Range as composition (scheme `comp`, not promoted)

Instead of a RANGE class, the two ends carry the range's kind (MONEY / DATETIME / MEASURE / CARDINAL, decided from the surface) and the
connector word (`se`, `to`, `से`, `முதல்`, a lone dash) is `JOIN`. Projection back: a maximal run `KIND (JOIN KIND)+` is one RANGE, and so is a
run whose token has a digit-dash-digit inside (`₹500-800`, `2-3 din`), unless it is an ISO or d-m-y date. A stray `JOIN` is PLAIN.

## 4. Sub-kinds left to code (not learned)

The surface decides each of these once the leaf class is known, so they stay in the readers: date / time / year inside DATETIME, percent /
duration / unit inside MEASURE, money scale words, PAN / IFSC / pincode shapes inside ID. Read style of codes (digits singly vs groups) follows the
ID rules. NAME sub-types (person / place / org) were dropped: the eval and v4a call places PLAIN. (The sweep behind this: `tagger/experiments/two_level/p1/meta_patterns.md`.)

Two pieces of context the renderer needs come from neighbours, not from a tag: the noun after an ordinal (Hindi gender: `चौथी EMI`) and the
unit after a fraction. The renderer reads both from the next token (the ordinal's gender can also come from the `ORDINAL.fem` context value, `docs/components/tags_v6.md`).

## 5. Mappings

| from | to | how |
|---|---|---|
| v3e (gemma_v1, 14) | v16 | `tagger/experiments/two_level/build_data.py:rule16`: ABBREVIATION -> TITLE; PLAIN `en` short forms in the table (internal dot or slash, or a known stem; `No.` only before a number) -> SHORT; slash scores in RANGE and dose patterns -> SCORE; `NUM se/to NUM` (one-token first end) -> one RANGE |
| v16 / v7 leaf | 14 | TITLE, SHORT -> ABBREVIATION; SCORE -> CARDINAL (`shared/tags_v7.py` `TO14`; the sprint's own copy is `schemes.TO14`) |
| v16 | span renderer | `frontend/renderer/spans.py` reads v16 classes directly |

## 6. The sprint's data

Files on the cluster `workdir/member_a/tagger_v5/data/` (not in git): `v5_real_train` (58,554), `v5_synth_train` (57,080), `v5_train` (both, 115,634), `v5_dev`
(3,509), `v1sub_rule16` (the real rows with v3e labels moved to v16 by rule), `gemma_v1_rule16` (296,335). Builders: `dataset_generation/data/tagging_v5/`,
`tagger/experiments/two_level/build_data.py`. Oracle and sprint results: `tagger/experiments/two_level/README.md`, `docs/reports/tagger_v5_sprint.md`.
