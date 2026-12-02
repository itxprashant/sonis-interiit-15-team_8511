# punct_audit: what the Part 3 frontend does to punctuation

**Question.** For every punctuation mark in a reply (sentence marks, clause marks, brackets and quotes, ellipsis), does the spoken text keep it,
and where it does not, which stage dropped it? A lost mark costs the voice bridge a pause (`frontend/bridge/README.md`: minor `, ; : -` and
brackets, major `. ! ? ।` and line breaks); a lost full stop merges two sentences and breaks long-text chunking.

**Inputs.** `eval/data/labels_v7/{val,test,devr,hw}.jsonl` (1,187 / 511 / 1,312 / 100 rows; text = the row's whitespace words joined, labels =
`eval.runner.data.v7_tags(row)["labels"]`, the gold the final tagger is scored against) and `eval/data/bhojpuri/final.jsonl` split `validation`
(654 rows; labels = `eval.runner.data.gold_labels(row)`, the v14-style gold the bench decode level uses). 3,764 replies. None of these texts holds a
line break (checked against `eval/data/{clean,devr,handwritten}/final.jsonl`), so line breaks are probed synthetically (`probes.py`).

**Criterion.** Per mark: kept / lost / added / changed. A measurement, no pass/fail. The number that matters is **lost sentence marks**, then lost
clause marks and brackets.

## Run

```
PYTHONPATH=. /path/to/rime/.venv/bin/python -m eval.experiments.punct_audit.audit    # ~50 s, no torch
PYTHONPATH=. /path/to/rime/.venv/bin/python -m eval.experiments.punct_audit.probes   # 1,404 synthetic probes
```

Outputs (ignored) in `outputs/punct_audit/`: `summary.md` (per-set and per-stage tables, per-cause table with three examples each, ambiguous
abbreviation dots), `by_set_mark.tsv` (stage x set x mark x kept/lost/changed/added/excluded), `sentence_losses.jsonl` (every reply where a
sentence mark is lost or changed), `events.jsonl` (every mark event), `probes.md` / `probes.jsonl` (fact shape x mark matrix), `linebreaks.json`.

## Code state (the numbers are tied to this)

Another agent was editing `frontend/**` while this ran. Branch `fix/endterm-tagger-renderer`, HEAD `bcd3b6f7`.
`git diff --stat` at the **start** of the run:

```
 dataset_generation/data/final_v7/MANIFEST.md    |  20 ++
 dataset_generation/data/final_v7/README.md      |  55 ++++
 dataset_generation/data/final_v7/cells.py       | 341 ++++++++++++++++++++++++
 dataset_generation/data/final_v7/jobs/gen.sh   |  23 +-
 dataset_generation/data/final_v7/jobs/label.sh |  11 +-
 dataset_generation/data/final_v7/label.py       |  25 +-
 dataset_generation/data/final_v7/mine.py        |   4 +-
 dataset_generation/data/final_v7/write.py       |  58 +++-
 frontend/common/reading/tokens.py               |  11 +-
 frontend/common/reading/verbalisers/tamil.py    |  43 ++-
 frontend/common/short_forms.py                  |  31 ++-
 frontend/data/measure_units.tsv                 |  14 +-
 frontend/data/name_titles.tsv                   |   2 +-
 frontend/data/titles.tsv                        |   6 +-
 frontend/planner/cues.py                        |  37 +++
 frontend/planner/plan.py                        |  73 ++++-
 frontend/renderer/book.py                       |   2 +-
 frontend/renderer/codes.py                      |  41 ++-
 frontend/renderer/lexicons.py                   |  10 +-
 frontend/renderer/pipeline.py                   |   4 +-
 frontend/renderer/plain.py                      |   6 +-
 frontend/renderer/render.py                     |  44 ++-
 frontend/renderer/rules/README.md               |   1 +
 frontend/renderer/rules/common/DATETIME.star    |  19 +-
 frontend/renderer/rules/common/LETTERS.star     |   3 +
 frontend/renderer/rules/common/MEASURE.star     |  17 ++
 frontend/renderer/rules/common/RANGE.star       |   5 +-
 frontend/renderer/rules/common/slots.star       |   1 +
 frontend/renderer/rules/en/datetime.star        |   2 +
 frontend/renderer/rules/hi/datetime.star        |   2 +
 frontend/renderer/rules/hi/measure.star         |  13 +-
 frontend/renderer/rules/ta/datetime.star        |   2 +
 frontend/renderer/rules/ta/measure.star         |   6 +-
 frontend/renderer/values.py                     |  17 +-
 34 files changed, 873 insertions(+), 76 deletions(-)
```

At the **end** (final audit + probes): `git diff -- frontend | sha1sum` = `0dda1013523e476f8ae75268373bd98a6a8f4d0e`; each run prints its own hash at the top of `summary.md`.
The code moved during the run (the `tokens.py` / `short_forms.py` / `render.py` fix landed); rerun to refresh. My first runs reported 57 "lost"
sentence marks; they were the audit's own mistakes (titles and units counted as stops) and are not reported.

## Method and rules

Stages measured (all with **gold** labels on the raw text: the shipped sanitizer can change the word count, and gold labels cannot follow):

| stage | what runs |
|---|---|
| `sanitizer` | `frontend.common.sanitize.sanitize(text)` alone (default rules, as shipped) |
| `render` | `frontend.renderer.render.render(text, labels, pair, None, None, trace=)` (span renderer, no planner) |
| `plan` | `frontend.planner.render(...)`: the shipped path (planner + renderer; no transliterator, no fallback) |
| `chunker` | `plan`, but the facts are marked by `tagger.rule_chunker` (as `eval/experiments/bhojpuri/local_run.py` does): a stand-in for a tagger that misses or mis-spans facts; hi / ta by pair |

The shipped pipeline sanitizes first, then tags; with gold labels that order cannot be reproduced, so the sanitizer is measured on its own (its
output is never rendered). A real tagger's span errors are only approximated by `chunker`; a predicted-label run needs torch.

**What counts as a mark.** Edge marks of a whitespace word (leading and trailing runs, or a word of marks only): sentence `. ! ? । ॥`, clause
`, ; : - – —`, brackets/quotes `( ) [ ] { } " “ ” ‘ ’ '`, ellipsis (`...` `…`). A run of `!`/`?` is one mark (`???` -> `?` is a collapse, not a
loss). `।` and `.` are the same full stop (the language's own).

**Excluded as part of the fact** (decided on the input from the gold span; counted apart as "excluded", never in the tables):
1. any mark inside a span that is not on its last word (trailing) or first word (leading): `15/08/2025`, `Rs. 500`, `10 जनवरी, 2024`. Decimal points,
   times, e-mail and URL dots, range dashes and `500/-` are never edge marks at all;
2. a leading `-` before a digit or currency sign (`-1.8%`, `-₹4,320`): a minus, read as a word; a leading `'` before two digits (`'26`);
3. the dot of an abbreviation that does **not** end a sentence: a dotted word that is a short form (`frontend/data/short_forms.tsv`, name titles),
   an internally dotted one (`p.a.`, `மு.ப.`, `H.No.`), a single letter, or a TITLE / SHORT span. Only the audit's own list of *terminal*
   abbreviations (`p.a. a.m. p.m. etc. Ltd. Govt. Inc. Co. cr. mins. hrs. kms. ft. ...`) followed by a word that starts a sentence (end of reply,
   capitalised Latin word, native word that is no continuation: the audit's own copy of the rule) counts as a sentence mark. A dot followed by another
   mark (`p.a.,` `Govt.!`) is the abbreviation's own. These "ambiguous abbreviation dots" are listed in `summary.md` (56 in `plan`; the output
   keeps a full stop after 1): mostly mid-sentence abbreviations before a native word (`Dt. தருமபுரி`, correct to drop) or the last word of a truncated reply (`ரூ.`).

A lost mark is attributed to the span that covered its word in the gold labels (`fact span start/end: LEAF via <link>`, the link from the render trace)
or to a plain word; a mark lost only with the planner would be "planner rewrite" (none). The renderer moves marks (`mins…` -> `mins …`; `15th.` ->
`fifteenth August.`, the dot follows the reading): a lost and an added mark of the same literal within 0.15 of the reply length are paired as "moved"
(kept); brackets are never paired. **Added**: a mark in the output with no input mark; "inside a fact reading" = the renderer wrote it into a reading
(the commas of spelled phone numbers and codes, `सात शून्य शून्य, तीन`): by design, and the bridge reads each as a pause.

## Findings

### 1. Per set, shipped path (`plan`, gold labels)

| set | rows | sentence kept / lost | clause kept / lost | brackets+quotes kept / lost | ellipsis kept / changed | replies with any loss or change |
|---|---|---|---|---|---|---|
| val | 1,187 | 2,329 / 2 | 1,487 / 1 | 17 / 122 (+1 changed) | 10 / 5 | 51 (4.3%) |
| test | 511 | 1,018 / 0 | 653 / 0 | 10 / 14 | 4 / 1 | 10 (2.0%) |
| devr | 1,312 | 2,743 / 1 | 1,609 / 0 | 0 / 0 | 0 / 1 | 2 (0.2%) |
| hw | 100 | 205 / 0 | 173 / 0 | 7 / 7 | 0 / 0 | 7 (7%) |
| bho (validation) | 654 | 654 / 0 | 93 / 0 | 0 / 0 | 0 / 0 | 0 |

Per mark over all five sets, kept / lost / changed: `.` 4,717/3/0; `।` 670/0/0; `?` 449/0/0; `!` 67/0/0; `,` 3,311/0/0 (27 added outside a fact reading,
1,416 inside one); `:` 28/0/0; `;` 7/0/0; `-` 8/1/0; `—` 8/0/0; **`(` 0/53/0; `)` 0/57/1**; `"` 6/6/0; `'` 12/13/0; `[` `]` 2/0/0 each.
The `"`/`(`/`)`-kept columns here hold the brackets of facts (`[`, `]`) only; no `(` or `)` survives. Per-set per-mark: `outputs/punct_audit/by_set_mark.tsv`.

- `render` (no planner) differs from `plan` by one or two marks: the planner is not a cause.
- `sanitizer` alone: 0 sentence, clause or bracket marks lost on all five sets. It rewrites 8 ellipses (`...` before a space -> `.` or `,`, by
  design) and collapses `???` to `?`.
- `chunker` stand-in: sentence lost 1 (val) + 1 (devr); brackets lost 124 / 15 / 7 (val / test / hw): the same causes as `plan`, no new one.

**Reading of the sentence marks.** On gold labels the reader, the tokeniser and the planner lose no full stop. The three marks the audit reports as
lost are abbreviation dots whose sentence continues (`rate p.a. படி calculate`, `bihar me 200Rs. me`): the audit's rule is conservative, so read the
real count on the eval sets as 0 to 3. The user's known cases (`10 mins. Never`, `a.m.`, `p.a.` before a capital) are kept at this code state.
Words like `Govt. Ltd. p.a. hrs. approx.` occur only 26 times in the four labels_v7 sets, so the eval sets say little about them: the probes do.

### 2. Causes, ranked

Ranked first by lost sentence marks (all of them from probes, since the eval sets hold about 0), then by marks lost on the eval sets.

| # | cause | lost on eval sets (`plan`) | lost in probes | where |
|---|---|---|---|---|
| 1 | **A SHORT span's dot is dropped even where it is also the full stop.** `Ye Govt. Next baat` (SHORT label) -> `Government Next baat`; `ABC Pvt. Ltd. Next` -> `Private Limited Next`. Only `cr p.a. a.m. p.m. etc.` get the stop back; the plain path already knows the rule (`short_forms.py:126`, `_FINAL`). Merges two sentences. | 0 sentence marks (no such row) | `.` after `Govt.` `Ltd.`: lost in 4 of 4 cells (hi-en, ta-en) | `frontend/renderer/render.py:260-261` (drops the first `.` of a TITLE/SHORT span) and `:265-266` (restores it only for `_ABBR_END`, `render.py:43`, which lacks the `_FINAL` words of `frontend/common/short_forms.py:66`) |
| 2 | **Brackets and quotes are always dropped.** The leading `(` or quote is never written back, for a plain word or a fact span, and a trailing `)` is deleted on purpose. `(स्टेशन कोड:MAS)` -> `स्टेशन कोड M A S`; `(₹500)` -> `पाँच सौ रुपये`; `'Current Affair'` -> `Current Affair'` (unbalanced). 0 of 110 `(` `)` kept. | 143 marks in 59 replies (val 122, test 14, hw 7): plain-word leading 62, plain-word trailing 16, LETTERS span end 35 / start 6, other fact spans 24 | `)` lost in 76 of 78 (fact x pair) cells, `]` 60, `"` 78 | `frontend/renderer/render.py:259` (`punct = punct.replace(")", "")`; `lead` is read at :205-206 and not written back), `frontend/renderer/plain.py:112` (`p = p.replace(")", "")`) and `:115` (`(text or core) + p`, no `lead`; `:104` is the only branch that writes it) |
| 3 | **Ellipsis becomes several full stops.** `punct.replace(".", stop)` runs over `...`: Hindi `thayu...` -> `thayu।।।`, `ke..` -> `ke।।`. Each is a major mark: three empty sentence cuts for the bridge. The pipeline's sanitizer rewrites `...` before a space first (`sanitize.py:198-209`), so this shows only with `RIME_SANITIZE=0`, a glued `...`, or a direct `render()`. | 7 changed (val 5, test 1, devr 1) in `plan`; 0 through the sanitizer | `...` -> `।` in 29 of 39 hi-en cells | `frontend/renderer/render.py:267-268`, `frontend/renderer/plain.py:113-114` |
| 4 | **Closing curly quote / `]` after a multi-word fact.** `split_punct` takes only `"'` ahead and `,?!:;।.\"')` behind, so `“ ” ‘ ’ [ ] { }` stay in the core and the span no longer parses: `“10 mins”` -> `“ दस mins ”` (unit not read, quotes set apart). | 0 | `”` and `’` lost or mangled in 12 + 12 cells (multi-word spans) | `frontend/common/reading/tokens.py:115` (`split_punct`) |
| 5 | **A line break is folded into a space.** `render()` starts with `raw.split()`. The pipeline sanitizer turns each break into a full stop first (`sanitize.py:185-196`), so only a direct `render()` or `RIME_SANITIZE=0` loses it: `due hai\nPlease` -> `due hai Please`. | 0 (no break in the eval texts) | 3 of 4 line-break probes (`linebreaks.json`) | `frontend/renderer/render.py`, `render()` entry (`words = raw.split()`) |
| 6 | Audit limit, not a bug: the 3 mid-sentence abbreviation dots above | 3 | | |

Not causes (checked): the sanitizer (no mark lost; `???` -> `?`, ellipsis rewritten by design), the planner, the fallback and the transliterator (neither is in
the loop: `reader=None`, `word_native=None`), whitespace joining (`_join`, `sweep`, `tidy` keep the marks they are given).
Extra commas: 1,416 commas are written inside fact readings (spelled digits of phones, IDs, accounts); not in the source, a pause each, by design.

### 3. Fixes, in order

1. **SHORT-span stop** (cause 1): at `render.py:265-266` use `_ABBR_END` plus `short_forms._FINAL` (govt ltd inc corp co etc approx incl excl) so a stop returns after
   `Govt.` / `Ltd.` before a sentence start; `Dr. Mehta` stays untouched. Effect: stops the sentence merges (4 probe cells; 0 eval rows today).
2. **Brackets and quotes** (cause 2): in `read_span` (`render.py:205-206`, `:259`) put the leading `(` / quote back on the first item and keep `)` on the last item,
   except where the bracket belongs to the fact (the `core = lead[-1] + core` branch near `:217`, `(022) 2683 4410`); in `plain.py:112-115` emit `lead` and keep `)`.
   Effect: 143 minor pauses restored in 59 of 3,764 replies (1.6%; 3.6% of val); no sentence mark changes.
3. **Ellipsis** (cause 3): apply `replace(".", stop)` only to a single dot (`re.sub(r"(?<!\.)\.(?!\.)", stop, punct)`) at `render.py:268` and `plain.py:114`, or turn `...` into one
   stop. Effect: removes `।।।` (three empty cuts) on replies that skip the sanitizer; 7 gold-set replies.
4. **`split_punct`** (cause 4): widen the sets at `tokens.py:115` to `“‘«([{` ahead and `”’»)]}…` behind; run `frontend/common/reading` tests, every reader goes through it.
   Effect: curly quotes stop breaking multi-word facts; 0 eval rows.
5. **Line breaks** (cause 5): make `render()` call the sanitizer's `_breaks` (or split on `\n` before `raw.split()`). Effect: a direct call keeps the sentence end.

### 4. Proposed golden tests (`frontend/renderer/tests`, written for this audit, not training data)

Labels per whitespace word, v7 style; `hi-en` unless noted; `got` = the code at the end-of-run state.

| id | input | labels | expected | got now |
|---|---|---|---|---|
| G1 (cause 1) | `Ye Govt. Next baat` | `HI B-SHORT.hi HI HI` | `Ye Government. Next baat` | `Ye Government Next baat` |
| G2 (cause 1) | `ABC Pvt. Ltd. Next baat` | `HI B-SHORT.hi I-SHORT.hi HI HI` | `ABC Private Limited. Next baat` | `ABC Private Limited Next baat` |
| G3 (guard) | `Dr. Mehta ne Govt. ne kaha` | `B-TITLE.hi HI HI B-SHORT.hi HI HI` | `Doctor Mehta ne Government ne kaha` (no stop mid-sentence) | passes |
| G4 (guard) | `Wait 10 mins. Never mind.` | `EN B-MEASURE.en I-MEASURE.en EN EN` | `Wait ten minutes. Never mind.` | passes |
| G5 (guard) | `Wait 10 mins. ke baad aana` | `EN B-MEASURE.en I-MEASURE.en HI HI HI` | `Wait ten minutes ke baad aana` | passes |
| G6 (guard) | `rate 9.1% p.a. Next baat` and `rate 9.1% p.a. ke hisaab se` | `HI B-MEASURE.hi I-MEASURE.hi HI HI` / `... HI HI HI` | stop after `सालाना` in the first, none in the second | passes |
| G7 (cause 2) | `Aapka (₹500) Next ek aur baat` | `HI B-MONEY.hi HI HI HI HI` | `Aapka (पाँच सौ रुपये) Next ek aur baat` | `Aapka पाँच सौ रुपये Next ek aur baat` |
| G8 (cause 2) | `Aapka (bhai) Next ek aur baat` | `HI HI HI HI HI HI` | `Aapka (bhai) Next ek aur baat` | `Aapka bhai Next ek aur baat` |
| G9 (cause 2) | `Wo 'Current Affair' dekha` | `HI HI HI HI` | quotes kept on both words | `Wo Current Affair' dekha` |
| G10 (cause 2) | `Train (स्टेशन कोड:MAS) se chali` | `HI HI B-LETTERS.hi HI HI` | `Train (स्टेशन कोड M A S) se chali` | `Train स्टेशन कोड M A S se chali` |
| G11 (cause 3) | `Wait... Next baat` | `HI HI HI` | `Wait... Next baat` (one ellipsis, no `।।।`) | `Wait।।। Next baat` |
| G12 (cause 4) | `Aapka “10 mins” Next ek aur baat` | `HI B-MEASURE.hi I-MEASURE.hi HI HI HI HI` | `Aapka “दस मिनट” Next ek aur baat` | `Aapka “ दस mins ” Next ek aur baat` |
| G13 (cause 5) | `Aapka bill due hai\nPlease pay today` (call `render()` directly) | `HI` x 7 | `Aapka bill due hai। Please pay today` | `Aapka bill due hai Please pay today` |
| G14 (guard) | `pay Rs. 500. Next baat` | `HI B-MONEY.hi I-MONEY.hi HI HI` | `pay पाँच सौ रुपये। Next baat` | passes |
| G15 (guard, ta-en) | `உங்க KYC pending. Next இன்னொரு விஷயம்` | `TA` x 6 | unchanged | passes |

The probe matrix behind G1-G13 is `outputs/punct_audit/probes.md` (39 fact shapes x 13 marks x 2 pairs, plus plain and name words); rerun `probes.py` after each fix: the LOST cells should empty.

## Limits

- Gold labels, not predicted ones: the eval numbers are the renderer's, not the tagger's. The `chunker` stage approximates mis-tagged facts (same loss classes, no new cause).
- Sanitizer and renderer are measured apart; no stage runs both.
- No transliterator or fallback in the loop (`word_native=None`, `reader=None`).
- The abbreviation-dot oracle is the audit's own and heuristic: it can neither prove nor rule out a lost stop where a sentence starts with a lowercase word.
- The "moved" pairing is positional (0.15 of the reply): a genuine loss next to an unrelated added mark of the same literal can hide.
- The eval texts have no line breaks; cause 5 is a synthetic result.

## After the fixes (30 Nov, branch `fix/endterm-tagger-renderer`)

Fixes 1-5 landed in `frontend/renderer/render.py`, `plain.py`, `frontend/common/reading/tokens.py`; golden tests G1-G15 in `frontend/renderer/tests/test_punctuation.py`.
Design: (1) `_ABBR_END` includes `short_forms._FINAL`; (2) the leading bracket/quote is written back in front of the first item of the span (outside the reading), `)` and
closing quotes stay in the trailing marks, and the bracket that belongs to a number (`(022)`) still goes into the core; plain words keep `lead` (also untagged facts);
(3) an ellipsis (`...`) is left as written, one mark = one major cut for the bridge (`MAJOR` holds `.` and `…`), only a single dot becomes the language's full stop;
(4) `split_punct` takes `“ ‘ « [ {` ahead and `” ’ » ] } …` behind; (5) `render()` puts a full stop on the last word of each line that has no mark (the sanitizer's rule,
last line included; word count and labels unchanged). G13 therefore expects a stop after `today` too.

| set (plan, gold) | bracket+quote lost before -> after | ellipsis changed before -> after | sentence lost |
|---|---|---|---|
| val | 122 (+1 changed) -> 0 | 5 -> 0 | 2 -> 2 (the audit's mid-sentence abbreviation dots) |
| test | 14 -> 0 | 1 -> 0 | 0 |
| devr | 0 | 1 -> 0 | 1 -> 1 |
| hw | 7 -> 0 | 0 | 0 |
| bho | 0 | 0 | 0 |

Replies with any loss or change: val 51 -> 3, test 10 -> 0, devr 2 -> 1, hw 7 -> 0. Probes: 277 not-ok cells -> 0 of 1,404. Line-break probes: the direct call equals the sanitized render.
Output diff vs. before over labels_v7 val/test/devr (3,010 rows, gold labels, `frontend.planner.render`): 61 texts changed; with `eval.scoring.text.strict` on the accepted readings
of `eval/data/{clean,devr}/final.jsonl` (8,815 facts and others): 0 wins, 0 losses (no span flips).
