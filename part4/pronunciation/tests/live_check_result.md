# Live check result (real models, laptop CPU)

Protocol: `live_check.md` (written before the runs). Set: `live_check_manifest_hi.csv`, `live_check_manifest_ta.csv`
(24 rows each: 8 TEST clips x {k0 correct, k1 one-error} + 8 word-ID items). Date of run: 2026-11-29 (local).
Worktree HEAD 5407a7c plus uncommitted routing changes; Option C reference = `git archive` of `part4/final-best`
(5407a7c) in a scratch directory (tokenizer files copied from the worktree cache).

## Models actually used (HF_HUB_OFFLINE=1, all from the local cache)
- Hindi, both code bases: `ai4bharat/indic-conformer-600m-multilingual` @ `2a77d305` (pinned by `models.py`).
- Tamil Option C and `predicted_word`: `facebook/mms-1b-all` @ `3d33597e`, `tam` adapter.
- Tamil P6: MMS-1b-all (same), `cdactvm/w2v-bert-tamil_new` @ `e21e77a7`, IndicConformer CTC head from the local
  snapshot `fd8f3422` (first revision tried; `2a77d305` is also cached and complete, but was not the one used for Tamil P6).
- torch 2.14.1+cpu, transformers 5.20.2, onnxruntime 1.31.1.

## Results
| Check | What | Max abs diff | Max rel diff | Result |
|---|---|---|---|---|
| a | Hindi, new branch vs Option C (scratch): `score`, and all `--details` columns except `route` (24 rows) | 0 | 0 | PASS (scores files byte-identical; `margin` 0; text columns 0 differences; new `route` = `hindi:optionc`) |
| b | Tamil `p6`, live score vs exp(stored `p6_choice`), 16 Kathbath rows (8 clips x k0/k1) | 4.8e-7 | 1.9e-5 | PASS (tolerance 1e-3; the residual is the 6-decimal CSV rounding) |
| b2 | per-position GOPs vs stored | n/a | n/a | NOT VERIFIED: `--details` does not expose them; `--explanations` shows only the top flagged sounds and P6's stored per-position values were not compared |
| c | Tamil `optionc`, new vs Option C (scratch), 24 rows: score and all details columns except `route` | 0 | 0 | PASS (scores files byte-identical; `route` = `tamil:optionc`) |
| d1 | `predicted_word`, Hindi 8 items: new vs Option C (scratch), margin | 0 | 0 | PASS (8/8 equal, 8/8 = spoken word; margins equal to the stored Option C margins) |
| d2 | `predicted_word`, Tamil 8 items: new (p6 run) vs Option C (scratch) | 0 | 0 | PASS (8/8 equal; margins identical; p6 and optionc Tamil runs give identical words and margins) |
| d3 | Tamil words vs P6 stored `mms_tam` decisions (`p6_wid_ta_rows.csv` margin sign) | see note | | PASS for the decision (8/8 same sign; 7 of 8 margins equal to 4 d.p.). Item 2152: live margin 11.2069 vs stored 5.4487 |
| e | End to end `--details --explanations`, Hindi and Tamil p6 runs | | | PASS: 24 rows in manifest order, columns `clip_id,criterion,score,predicted_word`, all scores finite in [0,1], no fallbacks, predicted_word non-empty on every pair row; details has the 10 old columns + `route`; explanations have the 9 documented columns (Hindi 10 rows / 9 clips, Tamil 11 rows / 10 clips, finite GOPs, times filled); `run_info.json` routing = Hindi option C (ic), Tamil p6 |
| f | Tamil P6 with the IndicConformer snapshot unreachable (cache holding only MMS and cdac, `PRON_IC_SNAPSHOT` set to a non-existent path) | | | PASS: exit 1, no scores file, message "the Tamil P6 scorer needs a local snapshot of the gated model ... None found in the Hugging Face cache ... or run with --tamil_method optionc"; no silent fallback |

Note on d3, item 2152 (spoken இந்திய, partner இந்தியா): the sentence contains the spoken word twice. The stored P6
margin is for the swap at the item's position; the CLI's `pair_texts` swaps the occurrence it finds first. The frozen
Option C code on `part4/final-best` gives the same 11.2069 as the new branch, so this is existing Option C behaviour
(CLI minimal-pair matching vs the study's position-based items), not a regression; the predicted word is the same.

Per-clip live-vs-stored P6 scores (live / exp(stored)) agree to 6 decimals on all 16 rows, including the k0/k1 pair
whose scores are equal (0.922720, clip 90-f) and the high/low extremes (0.969665 ... 0.009309).

## Time and RAM (laptop, 16 GB, model jobs under `tools/heavy_lock.py`)
| Run | Wall time (excl. lock wait) | Peak RAM |
|---|---|---|
| Hindi Option C, scratch / new (24 rows) | 26 s / 21 s | not measured (the sampler was added after these runs) |
| Tamil Option C, scratch (24 rows) | 67 s | not measured (same reason) |
| Tamil Option C, new | 78 s | largest python process about 4.4 GB, lowest free RAM seen about 1.9 GB |
| Tamil P6, new (3 models, 24 rows, with explanations) | 141 s | about 4.4 GB, lowest free RAM seen about 1.7 GB |
| Failure test (loads MMS, cdac, then stops at IC) | 27 s | about 4.3 GB |
RAM figures are sampled every 3 s (process list), so they are lower bounds. MMS-1b-all fitted on the laptop; no
cluster use was needed. The lock was held by another local job for roughly 40 minutes before the first run; Hindi runs
were then started with `--poll 2`.

## Observations
- In the failure test the Tamil P6 run loads MMS and cdac (about 27 s) before the missing IndicConformer is detected,
  because the models load in the order mms, cdac, conf. The stop is clear but late; checking the IndicConformer
  snapshot first in `prepare()` would fail fast (proposal only, not applied).

## Not verified
- Per-position P6 GOPs (not exposed by `--details`); explanation contents against the study.
- Only 16 scored clips per language and 8 word-ID items per language; the full 900-row reproduction remains the cached
  check (`check_p6_tamil_cached`). Hindi P6 is not part of this branch.
- Hindi/Tamil Option C RAM for the first three runs; the `2a77d305` snapshot as the Tamil IndicConformer source.
- No cluster run, no private human recordings used, no TTS audio.
