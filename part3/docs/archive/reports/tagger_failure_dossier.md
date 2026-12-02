# Tagger failure dossier (sprint M1, 2026-11-19)

Question: where does the Part 3 pipeline lose spoken-form accuracy on the **validation** split, and how much of that loss belongs to
the tagger? Inputs: run `outputs/holy/v5_val_base` (V2_s1234 tagger, IndicXlit, regex renderer; 1,187 replies, 26,620 words), tables
`outputs/tagger_v5/dossier_val/tables.md` (made by `eval/experiments/tagger_error_analysis/analyze.py`), the definition diff
`tagger/experiments/two_level/p1/definition_diff.md`, the meta-pattern sweep `tagger/experiments/two_level/p1/meta_patterns.md`, and
the decode-level failures `outputs/tagger_v5/renderer_loss_samples.txt`. The test split was not read.

## 1. Headline

| system | facts | names | others | reply score |
|---|---|---|---|---|
| tagger alone (`tag_ok`, strict span + class) | 92.4 | 86.2 | 61.8 | — |
| regex@decode (gold tags → renderer) | 95.6 | 90.8 | 66.7 | 94.9 |
| regex@e2e (tagger tags → renderer) | 93.9 | 90.6 | 64.2 | 92.7 |

Swapping gold tags for the tagger's tags at the same readers costs **1.7 facts points** (39 spans lost, 5 gained), **0.2 names** and
**2.5 others** (94 lost, 50 gained). The renderer with **gold** tags misses 4.4 % of facts, 9.2 % of names and **33.3 % of others**. On
others, the renderer and the strict scorer cost about 13 times as much as the tagger.

## 2. Where the loss is, by cause

Each line gives the size on validation and the evidence. "Text" means the strict spoken-form check on `regex@e2e`.

### (a) Definition mismatch: the tagger follows v3e, the eval follows NORMALISE

The eval row has two layers made by two prompts: gold spans and classes come from the NORMALISE prompt plus `clean.py` rules, while the
token `tags` come from v3e. A tagger trained on v3e labels (gemma_v1) learns layer 2 and is then scored against layer 1.

| disagreement | val spans | tagger now | text cost |
|---|---|---|---|
| range joined by a word (`4 se 7 baje`, `10 am முதல் 12 pm`) | 131 | tagged RANGE 15/131 | 21 facts (108 vs 129 ok with gold tags): the largest tagger cost |
| short forms (`Opp.`, `A/c`, `Tab.`, `w.e.f.`, `asap`) | 288 | tagged ABBREVIATION 1/288 (PLAIN 196, LETTERS 73) | 24 (70 vs 94), but the renderer misses 194 of 288 even with gold tags (e) |
| person name inside an email / UPI handle | 69 | NAME 0/69 | 0 (23 ok either way: the renderer reads the handle whole) |
| head word + number, model numbers (`seat 42`, `Dolo 650`, `iPhone 15`) | 68 | number only | small; mostly span extent |
| station codes, `UPI ID`, unseen caps acronyms | 64 | ID 40, PLAIN 24 under v3e | LETTERS 83.3 % token accuracy |
| fraction before a unit (`2½ ghante`) | 62 | MEASURE (78 tokens) | small in text (MEASURE reader says the fraction) |
| acronyms the eval expands (`FY`, `SOS`, `COD`, `IST`) | 62 | LETTERS | needs an expansion lexicon |
| scores / ratios / dose patterns (`245/3`, `3:1`, `1-0-1`) | 33 | RANGE | read as ranges or clock times (`3-1` → "three to one") |
| ordinal before a non-month noun (`31st EMI`) | 26 | CARDINAL / DATETIME | ORDINAL 89.4 % token accuracy |

Prompt v4a fixed rows 1, 5 and 10 on paper; it was never run. Prompt v5a (`dataset_generation/data/tagging_v5/prompt.py`) keeps those fixes and
adds TITLE / SHORT (row 2, row 7) and SCORE (row 8).

### (b) Scarcity and distribution shift in gemma_v1

- **FRACTION:** 60 training spans, against 133 in validation. Token accuracy is 48.8 %: 78 of 215 tokens are tagged MEASURE.
- **Short forms:** 40 training spans, against 58 for the sweep's word-short-form shape in validation; 288 under the eval's wider definition.
- **ORDINAL** 3,153, **ABBREVIATION** 2,093, **PHONE / EMAIL** under 500 each on ta-en.
- **Rows with no fact:** 49.7 % of training rows (after dropping 30,409 `claude_synth` rows) have no span. Validation has 0 % such rows, and
  75 % of its rows have 3–6 spans. The hand-written set is denser still: 53 % of rows have 6 or more spans.
- **Bare years:** 30 % of training DATETIME spans are bare years (8,160), against 20 in validation.

So the training mix is span-poor and skewed toward the easy classes. gemma_v5 targets this with dense synthetic replies: every brief names 1–3
phenomena plus a confuser, and the scarce families are up-weighted (`dataset_generation/data/tagging_v5/targets.py`).

### (c) Model error under a consistent definition

These are classes where the definitions agree and the tagger still errs:

- **ID → PLAIN:** 62 of 804 ID tokens. Mostly codes with letters, or a group of a split code.
- **ID ↔ PHONE / CARDINAL:** 21 tokens each way. The training labels themselves split 10-digit numbers starting 6–9 into ID 62 % / PHONE 38 %, so
  part of this confusion is learned from inconsistent labels.
- **CARDINAL:** 54.9 % token accuracy. Spread over PLAIN (43), RANGE (21) and MEASURE (17).
- **NAME → PLAIN:** 41 tokens. Capitalised hi/ta words are NAME only 27.6 % of the time in training, so the tagger is right to hesitate.

The CRF's confidence finds a large part of these: words below confidence 0.9 are 5.1 % of all words and hold 37.8 % of type errors. Below 0.99,
11.3 % of words hold 64.7 % of errors. A confidence-gated fallback (a rule, or a second opinion) is cheap to try.

### (d) Gold noise and convention drift

- **Span language:** there is no separately written language gold. The `langs` field is v3e's guess. The scorer accepts a reading in either
  language of the pair, so a language "error" costs text only 13 times on validation (section 7 of the tables).
- **Reading-language conventions differ between sets:** hand-written CARDINAL gold lang is en 84 %, validation 17 %, training 9 %. A single
  learned rule cannot fit all three, and the scorer accepting both makes this mostly harmless.
- **Code rules that override NORMALISE:** `clean.py` runs `rule_base_kinds`, `rule_keep_source_range_words` and `rule_upi_handle_spelled` after
  NORMALISE. Every one of them is a convention the tagger has to learn from data that never saw it.

### (e) Renderer loss (with gold tags)

These are failures at decode level, i.e. text wrong even with gold tags (`renderer_loss_samples.txt`):

| class | decode misses | what goes wrong |
|---|---|---|
| ABBREVIATION | 194 | short forms not expanded (`Tab.`, `Syp.`, `Inj.`, `asap`, `ரூ.`, `txn`, `IST`); `छ.` becomes `छ।` |
| MEASURE | 83 | Latin unit left unconverted next to a native number (`पाँच minutes`, `चौबीस ghante`); `mg/dL` read as `mg dL`; glued Tamil units `8ஜிபி` |
| PLAIN | 73 | untagged digits and symbols in words |
| ORDINAL | 59 | Hindi gender: the reader always says masculine -वां where -वीं / -वें is wanted (`चौथी EMI`, `ग्यारहवीं बार`) |
| ID | 56 | hashtag rewrite beats the ID tag (`#TKT8841`); groups read as numbers |
| FRACTION | 50 | `पाव`, `पौन`, `दो बटा तीन` given where the list expects `एक चौथाई` / `तीन बटा चार` (partly the scorer, see f) |
| CARDINAL | 43 | roman numerals (13 in validation) have no reader; head-word spans |
| LETTERS | 11 | — |

Most of these are renderer work, not tagger work. Two of them need the tagger to supply more: the short-form expansions need to know that a token
is a short form rather than a word ending a sentence, and the ordinal gender needs the noun that follows (an agreement cue). Schema v5 gives the
renderer both: SHORT as its own class, and the range roles plus the following noun as features.

### (f) Scorer strictness

The strict check matches against a list of accepted spoken forms. Several decode-level "misses" are correct speech in a form the list leaves out:
mixed-script MEASURE (`पंद्रह minutes`), `पाव` for ¼, `तीन दशमलव दो किलो` without `-ग्राम`. The LLM judge (`eval/runner`, `judge` stage, Gemma 31B
with xgrammar) re-checks every strict miss. Its numbers on this run go below when job 190738 finishes. Judge v2 (sprint M6) targets exactly these
families: mixed-script units, fraction words and gendered ordinals.

## 3. What this means for the sprint

1. **The tagger is not the main loss on facts.** Fixing word-joined ranges alone recovers 21 of the 34 facts the tagger costs
   (98.2 % class-run rate without them, against 92.4 % with them). That is a labelling-definition fix (v5a) plus range composition in the schema.
2. **On others, the renderer dominates.** Short-form expansion, unit conversion next to native numbers, ordinal gender and roman numerals
   together cover about 400 decode misses. Only the first two need new tagger information (SHORT, and the joined unit).
3. **Data:** a dense, confuser-rich synthetic set (gemma_v5) to fix scarcity (FRACTION, short forms, SCORE, ORDINAL), and v5a labels on a gemma_v1
   subset so the classes are consistent with the eval definitions.
4. **Measure the scorer** with the judge before deciding that a renderer change helps; strict-list misses that the judge accepts are not renderer work.

## Judge on this run (job 190738)

Judge v1 (Gemma 4 31B, xgrammar) on regex@e2e, validation: facts strict / judge hi-en 96.5 / 86.7, ta-en 90.8 / 88.0; the span verdict
alone (no reply gate) 98.3 / 97.5; others 64.2 / 63.9. So on spans the judge is more lenient than the accepted lists (79 facts it accepts that the lists lack),
and the reply gate removes about 10 points: the judge calls 13-15 % of replies `changed`. A hand read of 160 sampled spans (`eval/experiments/judge_v2/`)
puts strict at 87.9 % agreement with a careful human and judge v1 at 85.5 %. 63 of judge v1's 68 errors there are that gate, triggered by
non-item words (`/` read as "or", `बजे` dropped, `Tab.` as `तब`). That is what judge v2 fixes (`misread` no longer gates, `rewritten` does).
For the tagger the judge changes nothing: the tagger-caused losses (1.9 % of facts) are also wrong for the judge.

## Label definitions fixed (prompt v5a acceptance, 2026-11-19 00:16 IST)

Gemma 4 31B with prompt v5a on the 1,187 validation replies, against the v3e labels gemma_v1 was trained on (runner's tag_ok, 14-class projection):
facts 93.4 -> **99.0** (RANGE 47.6 -> 99.0), names 87.6 -> 87.6, others 63.2 -> **78.6** (ABBREVIATION 27.4 -> 75.3, ORDINAL 84.5 -> 96.8,
CARDINAL 66.3 -> 76.7). So cause (a), the definition mismatch, is most of the facts gap and about 15 points of the others gap. What is left is
structural (names inside emails, fractions before units, product names as ID): `tagger/experiments/two_level/results/accept_v5a_val.md`.
