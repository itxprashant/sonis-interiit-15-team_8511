# Balance plan: more rows for the scarce classes

Status: **done (2026-11-05).** Job 152557, 740 rows; audited; merged into `data/clean` (675 balance rows kept).

## Problem

Class counts in `data/clean` (1,191 rows) run from ID 964 down to ORDINAL 11 and FRACTION 0. Per-class scores on the small
classes are noise, and FRACTION cannot be measured at all.

## Approach

Add one new slice, `balance`, through the existing pipeline (WRITE → tag → NORMALISE → CHECK → export), the same prompts and the
same checks. What changes is only what each brief plants.

- **Each reply plants 3 spans:** one scarce official fact (RANGE, EMAIL or PHONE, so every reply keeps a PS fact) and two scarce
  others (FRACTION, ORDINAL, PLAIN, MEASURE, CARDINAL, LETTERS).
- **Nothing from the large classes:** no ID, MONEY or DATETIME is planted, so the gap closes. Names go in a quarter of replies.
- **Deficit-driven:** every slot takes the class furthest below target, so classes finish level.
- **Surfaces come from code** (`rare.py`), as for the grid slice. Gemma writes only the words around them, and the fraction,
  ordinal and count surfaces hold just the number, so the word around it is what makes the meaning clear.
- **Class enforced:** `check_gold` fails a reply unless each planted surface is annotated alone with its planned class, and the
  FIX turn repairs it.
- **Hard cases:** 30 % of replies use the catalogue `rare.HARD` (14 cases: a fraction next to a slash date, an ordinal beside the
  same day in a date, 1.5 L as litres, a symbol alone and inside a fact, ...), written like `traps.py`, with `trap` ids and an
  annotator note, so the report can separate them.
- **Duplicates:** new rows are deduplicated against the existing set and the training templates.

## Target

Every under-represented class to about 300 spans (`BALANCE_TARGET`, per class `BALANCE_OVERRIDES="PLAIN=200"`).

| class | now | to plant | after |
|---|---|---|---|
| ID | 964 | 0 | 964 |
| NAME | 726 | 0 (+ about 150 incidental) | about 880 |
| DATETIME | 683 | 0 | 683 |
| MONEY | 627 | 0 | 627 |
| ABBREVIATION | 537 | 0 | 537 |
| LETTERS | 303 | 0 | 303 |
| PHONE | 215 | 85 | 300 |
| CARDINAL | 165 | 135 | 300 |
| MEASURE | 92 | 208 | 300 |
| RANGE | 79 | 221 | about 325 |
| EMAIL | 77 | 223 | about 325 |
| PLAIN | 25 | 275 | 300 |
| ORDINAL | 11 | 289 | 300 |
| FRACTION | 0 | 300 | 300 |

The largest class is then about 3x the smallest, against 88x (ID to ORDINAL) today. Briefs: about 740, sized for a 90 %
survival rate (`BALANCE_YIELD`); the raw run had 98 % and the 16-reply smoke 100 %. The others need the most slots, so RANGE
and EMAIL land slightly over target.

## Splits

- Existing rows keep their split: `data/clean/splits.json` pins all 1,191, and the clean build is byte-identical with it.
- New rows go 70/30 validation/test by the same class x pair stratification, counting the pinned rows, so every class stays
  about 30 % in test. Test grows to about 550 rows.

## Steps after approval

1. `shared/jobs/sync.sh balance-smoke`: 16 replies. Read them by hand, tune `rare.py` or the prompt if needed.
2. `shared/jobs/sync.sh balance-full`: about 1 h on 1 A100, about 4 credits.
3. Copy `final.jsonl` to `data/raw_balance/` (frozen, like `raw/`).
4. Audit the rows as for the first batch (Sonnet agents, patches into `data/clean/patches.jsonl`). This mattered: the first
   audit changed 213 of 444 native-script rows. New risk: fraction readings in Tamil and Hindi.
5. `python -m eval.curation.clean`, then check the class table against the target above, and review a sample in `review.html`.

## Risks

- **Rows get less natural.** Three planted items in one short reply, with no large-class facts, is denser and more uniform than
  real text. `balance` stays a separate slice, so the bench can report with and without it. The headline score should stay on
  the other slices, or be weighted per class.
- **PLAIN has only 6 symbols** (`& + = @ / ~`). 300 spans repeat each about 50 times: more rows, not more coverage.
- **FRACTION has 14 surfaces and ORDINAL about 21 numbers**, with several written forms. Repetition is real but less severe.
- **The tagger saw few of these** in training, so low `tagger` scores on them are expected and useful.
- **Audio cost grows by half** for the holy bench as test grows from 367 to about 550 rows.

## Extra slice (28 Nov)

A small, test-only addition (`--set extra`, `eval/generator/extra.py`), through the same pipeline as `balance`. Purpose: replies the test
split lacks, English-only agent text and the thin classes SCORE, ORDINAL, FRACTION, CARDINAL.

- **English-only** (about 20 survivors per pair): the whole reply is English (Indian conventions: lakh/crore, dd/mm, +91). The pair
  label stays hi-en / ta-en (the speaker's TTS voice). Switch: brief field `english_only: true`; `prompts.write_messages` then swaps the
  two language bullets of `WRITE_SYSTEM` for `WRITE_LANG_ENGLISH`, drops the mixed-language examples and style references, and the
  critic's `mixing` axis accepts English. Every other brief renders byte-identically. Facts are planted as in a grid reply. Exported
  rows carry `english_only: true`, trap id `E_english_only`.
- **Thin classes** (about 30 survivors per pair): 2-3 planted items plus one official fact; trap id `E_thin`. Every third reply is a
  score reply in a domain that has scores. `rare.score_surface` shapes: match `3-1`/`2:0`, rating `2/5`, ratio `4:1`, innings `245/3`,
  by (a bare margin, the writer adds wickets/runs). Scores are planted as CARDINAL (the gold folds SCORE into it). `rare.thin_ordinal`:
  Latin `3rd`, Tamil `3வது`/`3-வது`/`3ஆம்`, Hindi `5वां`/`5वीं`/`5वें`, with uses for feminine (kist, baar, tareekh) and oblique (`floor pe`) contexts.
- **Sizes:** `EXTRA_ENGLISH=20`, `EXTRA_THIN=30` per pair, `EXTRA_YIELD=0.8` (25 % overprovision): 126 briefs. `python -m eval.generator.extra` prints the plan.
- **Dedupe:** against `raw` + `raw_balance` rows and the training templates. **Ids:** `extra:{pair}:{i:04d}`.
- **Splits:** `eval/curation/clean.py` reads an optional `eval/data/raw_extra/` and sends every `extra:` row to `test` in code
  (`TEST_ONLY`). `splits.json` is untouched. Without `raw_extra/` the rebuild is byte-identical.

```
submit -q debug -l walltime=00:30:00 -v SET=extra,LIMIT=4,EVAL_SET_OUT=$W/eval_set_extra_smoke eval/jobs/build.sh    # smoke
submit -l walltime=01:30:00 -v SET=extra,EVAL_SET_OUT=$W/eval_set_extra eval/jobs/build.sh                          # full
```
Then copy `final.jsonl` to `data/raw_extra/` (frozen), audit as for balance, and run `python -m eval.curation.clean`.
