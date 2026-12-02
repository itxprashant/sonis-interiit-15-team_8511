# renderer_v5: decode-level misses of the regex renderer on validation, and the TITLE / SHORT / SCORE bridge

**Question.** With gold tags (decode) and with V2 tags (e2e), where does the regex renderer lose spoken-form accuracy on the
`others` group of eval validation (tag_ok facts 92.4 / names 86.2 / others 61.8 for the tagger), and can general, near-certain rules
and lexicon close it without lowering facts or names? Also: bridge the three v5 tagger classes (TITLE, SHORT, SCORE).

**Inputs.** `eval/data/clean` validation split only (the test split was never read or scored). Runs:
`OUT_DIR=outputs/tagger_v5/rr_agent SPLIT=validation python -m eval.runner.bench run regex decode|e2e` then `... bench score`
(cached xlit JSONs; before = `outputs/tagger_v5/rr_base`).

**Criterion.** decode and e2e others up; facts 95.6 / 93.9 and names 90.8 / 90.6 unchanged; `run_all.sh` 397+ pass / 0 fail with the
`baseline_snapshot` DIFF list identical to HEAD; pytest at its 2 known failures; no eval strings or ids in tables.

## Result (validation, decode / e2e, others)

| change | decode others | e2e others |
|---|---|---|
| before (rr_base) | 66.7 | 64.2 |
| short-form lexicon (~70 en rows, Tamil / Hindi rows, `cs:` case-sensitive rows, Latin ABBREVIATION retry in en, all-caps unknown -> letters) | ABBREVIATION 51.6 -> 95.3 | 44.4 (tagger rarely says ABBREVIATION; SHORT fixes it) |
| Hindi ordinal agreement (written suffix, feminine noun, oblique before a postposition) | ORDINAL 68.4 -> 79.7 | 61.0 -> 75.4 |
| units (kg/ml/kWh/sq.ft/mg/dl..., count words via `unit_words.tsv` inside MEASURE only) | MEASURE 57.2 -> 85.1 | 58.2 -> 86.1 |
| standalone PLAIN symbols (`/ + ~ = # @`, `x` between numbers) | PLAIN 60.1 -> 92.9 | 60.7 -> 92.3 |
| short product / seat / model codes (`seat 42`, `Galaxy S24`, `FY24`, `OpenAI`) | ID 54.8 -> 71.8 | 63.7 -> 69.4 |
| fractions (thirds / quarters in Hindi, `மூன்றில் ஒரு பங்கு`) | FRACTION 74.7 -> 97.0 | 72.2 -> 94.9 |
| **after** | **88.7** | **75.3** |

Facts and names did not move (95.6 / 90.8 decode, 93.9 / 90.6 e2e). No change helped decode and hurt e2e.

## Bridge

`route.to_reader_labels` maps `TITLE` and `SHORT` to the ABBREVIATION path (title words vs short-form expansion are already told apart
by the token) and reads `SCORE` with `tags/score.py` (parts as numbers, joiner by separator and language: `3-1` three one,
`178/6` one hundred seventy eight for six, `4.9/10` ... out of ten, `4:1` four to one / तीन अनुपात एक / மூன்றுக்கு ஒன்று, `24x7`
twenty four seven, `1-0-1` one zero one, `3 × 10` three times ten). A SCORE span that is not score-shaped falls back to a number
reading. Old 14-class labels are unchanged. The SCORE gain is not in the table above (it needs v5 tags): gold CARDINAL / ID
score spans (3:1, 178/6, 720/720) read as digits or `by` today.

## Notes

- Some misses are scorer-list gaps, not renderer errors (`तीन दशमलव दो किलो`, `forty MBPS speed` flagged by a forbidden reading,
  `LPA limit`, `/annum`); a few gold readings are noisy (ordinal before attempt / reminder).
- Goldens: `frontend/regex_based/tests/test_v5_bridge.py`; changed old goldens: 3/4 and 2/3 Hindi (`test_render_v2_cases.py`),
  `2nd floor pe` -> दूसरे (`test_adapter.py`), WFST fraction reference (`frontend/wfst/tests/test_ordinals.py`).
