# Live check protocol (written before any live run)

Goal: with the real models, show that branch `part4/finalbestclaude` gives (a) Hindi = Option C of `part4/final-best`
(5407a7c), (b) Tamil `--tamil_method p6` = P6's stored scores, (c) Tamil `--tamil_method optionc` = Option C.

## Fixed live set (chosen before any live number)
Source: the P6 study (`pronunciation_p6`), public Kathbath audio only (no private recordings).
- Clip scoring, per language: the first 8 TEST clips (split = test in `results/p6_final_{hi,ta}_rows.csv`, file order =
  manifest order, DEV = first 90 clips are excluded), each as `k0` (correct text) and `k1` (one written-in error):
  16 rows per language.
- Word ID, per language: the first 8 items by item id of `results/p6_optionc_wid_{hi,ta}.csv` (the P6 word-ID TEST
  items) whose decoded wav exists locally; text = sentence with the spoken word, `target_word` = spoken word,
  `contrast` = its partner (the expected answer is the spoken word). 8 rows per language.
- Manifests (Part 4 contract columns): `live_check_manifest_hi.csv`, `live_check_manifest_ta.csv` (24 rows each).

## Runs and comparisons
| id | run | compared with | quantity |
|---|---|---|---|
| a | Hindi, new branch vs scratch copy of Option C (git archive of part4/final-best) | each other | `score` (6 d.p. as written) and every `--details` column except `route` |
| b | Tamil `--tamil_method p6`, new branch | P6 stored `p6_choice` (log of score) in `p6_final_ta_rows.csv`, same row ids; CLI score = exp(stored) | clip score; per-position GOPs are not exposed by `--details`, so compared via `--explanations` GOP only if the same sounds appear (informational) |
| c | Tamil `--tamil_method optionc`, new branch vs Option C scratch copy | each other | `score`, every `--details` column except `route` |
| d | `predicted_word` of the 8+8 word-ID rows | new vs Option C scratch; vs P6 stored decision (`mms_tam` margin sign of `p6_wid_ta_rows.csv`, Option C margin of `p6_optionc_wid_*.csv`) | equality of the word; margin to 4 d.p. |
| e | end-to-end CLI of the new branch (default Tamil p6) with `--details --explanations` | contract | one row per manifest row in order, columns, finite scores in [0,1], files written |
| f | Tamil P6 with the IndicConformer snapshot unavailable | expected | non-zero exit, clear message, no scores file |

## Tolerances
- Hindi, a: scores identical to 1e-6 relative (the CSV has 6 decimals, so effectively equal strings); text columns
  equal; `margin` (4 d.p.) equal to 1e-4 absolute.
- Tamil P6, b: live score within 1e-3 absolute of exp(stored p6_choice) (CPU float paths differ slightly between the
  study's run and this run, and the study cached posteriors under possibly different thread/BLAS settings).
- Tamil Option C, c: scores equal to 1e-6 relative; same as a.
- Word ID, d: identical predicted word on every row (new vs Option C scratch); vs stored: same word, reported
  with margin differences; a flip is a FAIL unless the stored margin is within 1e-2 of zero.

## Pass/fail rule
Each check passes if every row meets its tolerance. The overall verdict "equal to Option C in Hindi" requires a and
the Hindi half of d; "equal to P6 in Tamil" requires b, the Tamil half of d, c and e. f passes if the run exits with
the ModelUnavailable message naming the model and `--tamil_method optionc`. Anything not run is listed as not
verified; a failure is reported with a diagnosis, the scoring code is not changed to make a check pass.
Live runs: laptop CPU, `HF_HUB_OFFLINE=1`, under `tools/heavy_lock.py`, one model job at a time.
