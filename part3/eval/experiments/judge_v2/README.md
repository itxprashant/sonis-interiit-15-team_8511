# judge_v2 (sprint G7 / E3)

**Question.** Does judge v2 (explicit per-span `out_of_pair` verdict; reply verdict `same | misread | rewritten`, where
`misread` does not gate the spans) fix the two recorded flaws of judge v1 (LOGBOOK 2026-11-15), and how often do strict and the
judges agree with a careful human read?

**Inputs.**
- v1 judge run on validation: the cluster `holy_out/v5_val_base_judge` (job 190738), copied to `outputs/tagger_v5/judge_v1_val/` (ignored).
- Calibration sample: `python -m eval.experiments.judge_v2.sample` (seed 4, `rng_for("judge_v2_calib", ...)`): ~120 fact/other spans where
  strict (`text_ok`) and judge v1 (`llm_ok`) disagree, ~40 where they agree, validation split only.
- `hand_read.jsonl`: my own verdict per sampled span (`hand_ok`, `why`), read from input, gold accepted forms and system output.

**Criterion.** Agreement of strict vs hand and judge v1 vs hand, per class and overall (`python -m eval.experiments.judge_v2.agree`).
Judge v2 is worth keeping if the v1 errors named in the report move the right way on the same spans (rerun v2 on the same run, compare
on the sample) and the controls hold (oracle ~100, raw ~0, cut `rewritten`).

**Code.** v2 is opt-in: `JUDGE_VERSION=v2` (`eval/scoring/llm_judge.py` `_V2_EDITS`, `eval/runner/judge.py`, `eval/jobs/judge.sh`).
v1 prompt and grammar are byte-identical when it is off (pinned by `eval/tests/test_llm_judge.py`). Changes against v1:
1. span verdict enum gets `out_of_pair` (Hindi in ta-en, Tamil in hi-en, other languages); the prompt says decide it first, from `said_as`;
   `not_appendix_b` loses its "language outside the pair" clause.
2. reply verdict `changed` becomes `misread` (words kept, a non-item garbled: `22K gold` as rupees, `<24 hrs`, `Jn.`) and `rewritten`
   (paraphrase, translation, wrong script, dropped/added content). `llm_ok` = span `correct` and reply `same` or `misread`.
3. cheap extras: a time read as a ratio ("बारह बाई पाँच" for 12:05) and stray extra words inside a reading are `wrong_fact`;
   `3/4` as `पौन`, `Sl. No.` left written are explicitly `same` (the 15 Nov noise).
Score/report: `llm_verdict` may be `out_of_pair`; REPORT section 10 gets a "Judge v2" table (out_of_pair counts, reply verdict counts).

**Run commands (lead runs them; do not submit from here).** From `eval/jobs/run.sh`'s host, `VARS` is appended to `submit -v`:
- (a) debug smoke (1 reply per pair x slice, validation split, writes `holy_out/v5_val_base_judge_v2_smoke`):
  `VARS=JUDGE_VERSION=v2,SPLIT=validation SRC=v5_val_base eval/jobs/run.sh judge-smoke`
- (b) full (writes `holy_out/v5_val_base_judge_v2`):
  `VARS=JUDGE_VERSION=v2,SPLIT=validation SRC=v5_val_base eval/jobs/run.sh judge`
  (`VARS` takes comma-separated `K=V`, which `submit -v` accepts.)

## Result of the hand read (v1 run `v5_val_base_judge`, regex@e2e, validation, 1,187 replies)

Sample: 160 fact / other spans (`sample.jsonl`, 120 where strict and judge v1 disagree, 40 where they agree), each read by me from
input, gold readings, output and (visible) judge verdict; criterion "would a TTS say the right thing in the pair's languages".
Weighted = re-weighted to the 3,706 judged regex@e2e fact + other spans (small cells, treat as +-5 points). Rows: `agree.py`.

| cut | n (weighted n) | hand ok % (w) | strict ok % (w) | judge v1 ok % (w) | strict = hand % (w) | judge v1 = hand % (w) |
|---|---|---|---|---|---|---|
| all | 160 (3706) | 90.6 (90.5) | 56.9 (80.2) | 50.6 (76.5) | 60.0 (87.9) | 57.5 (85.5) |
| facts | 87 (1995) | 92.0 (98.2) | 62.1 (93.9) | 44.8 (87.3) | 65.5 (94.6) | 50.6 (88.8) |
| others | 73 (1711) | 89.0 (81.5) | 50.7 (64.2) | 57.5 (63.9) | 53.4 (80.1) | 65.8 (81.7) |

Per class, weighted (strict = hand / judge v1 = hand, %): MONEY 93 / 90, DATETIME 92 / 94, ID 98 / 91, PHONE 100 / 79, EMAIL 88 / 23,
LETTERS 95 / 83, ORDINAL 33 / 67, FRACTION 59 / 69, MEASURE 74 / 87, RANGE 47 / 53, ABBREVIATION 95 / 96, PLAIN 74 / 75, CARDINAL 100 / 91
(raw per-class counts are 4 to 24 spans: use only for direction).

Findings (v1 judge errors vs my read, 68 of the 160 spans):
- 63 of them are "judge no, hand yes" with the span verdict `correct` (60) or `missing` (2) and the reply verdict `changed`: the reply gate.
  The `changed` reasons are non-item words (`/` dropped as "or", `बजे` dropped, `रुपये` added to an amount, `Tab.` as `तब`, `#` as `number`),
  noise the v1 prompt already declared `same`. This is v2 change 2 (`misread` does not gate a span). The v1 prompt did not stop the model flagging
  them, so v2 may still call some `rewritten`: check with the v2 run on this sample.
- 3 `wrong_fact` on readings I judge right: `3/4` as `पौन`, a Tamil sandhi spelling of 51,290 (`ஐம்பத்தொன்றாயிரத்து ...`), and one more. Not an
  out-of-pair issue; v2's `wrong_fact` text is unchanged for these.
- 2 judge-ok / hand-wrong: `चार तो आठ hours` (`to` read as Hindi `तो`) and `अड़सठ रुपये ruppes` (duplicate stray word): v2 adds "stray extra
  words inside a reading" to `wrong_fact`. Not exercised by the sample: no out-of-pair span (the regex@e2e system rarely reads Hindi in ta-en; the
  flaw showed on baseline@e2e in the 15 Nov test run) so the `out_of_pair` verdict is tested only by the controls, run it on a baseline run if wanted.
- Strict vs hand: 59 strict-wrong spans I read as right (31 others, 28 facts): unlisted but valid readings (ordinals `ग्यारहवां`, `पाव`, `एक बटा तीन`,
  dates without `தேதி`, `support dash help`, Tamil mixed-script ranges); 5 strict-ok spans I read as wrong (`to` read `तो`, duplicate word, unspelled handle,
  `ரூ.` left, `p.a.` left). Judge v1 and strict both over- and under-credit; the list lacks readings, the judge's gate loses spans.
- I did not see the out_of_pair flaw directly (see above) and my hand-ok is lenient on colloquial reading choices (`सवा दस`, `पौन`).
- Bias warning: the judge verdict was visible while I read.

Rerun for v2 comparison: `python -m eval.experiments.judge_v2.agree <v2 judge_gemma.json>` (same keys, v2 `llm_ok`).

## Result: judge v2 on the same run (2026-11-19 04:10, job 190878 -> `holy_out/v5_val_base_judge_v2b`, 5,587 calls, 0 malformed, 47 min)

Same 160 hand-read spans (weighted to the 3,706 fact/other spans of regex@e2e):

| cut | hand ok % | strict ok % | judge v1 ok % | judge v2 ok % | strict = hand % | judge v1 = hand % | **judge v2 = hand %** |
|---|---|---|---|---|---|---|---|
| all | 90.5 | 80.2 | 76.5 | 86.6 | 87.9 | 85.5 | **94.9** |
| fact | 98.2 | 93.9 | | 95.7 | 94.6 | | 96.6 |
| other | 81.5 | 64.2 | | 75.9 | 80.1 | | 92.8 |

Per pair, regex@e2e facts strict / v1 / v2: hi-en 96.5 / 86.7 / 94.9, ta-en 90.8 / 88.0 / 95.4 (span-only v2 96.9 / 97.0). The reply gate
no longer sinks correct spans (v1: 63 of its 68 errors). Left: PHONE (v2 = hand 86%: grouped digit readings called wrong), PLAIN (75%),
EMAIL (84%); v2 errs lenient on MEASURE/RANGE in 1-2 spans. **Decision:** judge v2 is the judge for the sprint report (still second to
strict, read both). Output of `agree.py`: `python -m eval.experiments.judge_v2.agree <judge_gemma.json>`.
