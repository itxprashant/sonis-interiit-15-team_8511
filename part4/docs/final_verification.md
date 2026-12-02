# Final hybrid verification results

Protocol: `docs/final_verification_protocol.md` (written before the live runs). Date 2026-11-29, laptop CPU (16 GB),
`HF_HUB_OFFLINE=1`, every model job under `tools/heavy_lock.py`, torch 2.14.1+cpu. Code under test: branch
`part4/finalhybrid` (run from the research checkout for caches, with `PYTHONPATH` and `python -P` pinned to the branch).
Raw outputs are in the git-ignored `outputs/final_verify/`.

## Verdict
0 crashes, 0 NaN/inf, every row finite or an explicit fallback on all manifests (H 6/12/4, B 21/45/21, R 12/12/12,
live 24+24). All comparisons within tolerance except one protocol tolerance that was too strict (item 2, noted).

## Automated tests (no model loaded)
`python -m pytest pronunciation/tests scoring/tests baselines/tests naturalness/tests`: **47 passed, 0 skipped** (37
inherited from the base branch, including the cached-P6 regression test that found the study folder on this machine,
plus 10 new: 4 naturalness default / degradation, 6 pronunciation guards / snapshot-first). The hybrid doc quoted 35
passed + 1 skipped for its isolated copy; the skipped optional cached-study test ran here.

## Results
| # | Check | Result |
|---|---|---|
| 1 | H vs stored hybrid outputs | naturalness max diff 0; pronunciation scores max diff 0, all 12 statuses and words equal; speaker raw and match probability diff 0 (4 rows) |
| 2a | B naturalness (21 rows, shared Audiobox cache) vs stored alternative E52 | max diff 0 (21/21). Vs stored finalbestclaude: equal except the jittered Hindi clip (4.1165 -> 2.1481, expected, jitter penalty) and 27_hi_wrong_sentence_audio (-0.0027, small jitter penalty) |
| 2b | B speaker vs stored finalbestclaude | 21/21 verdicts or fallbacks equal; max match-probability diff 0.009 (edge trim); raw max diff 0.085. The overlapping Tamil/Hindi row stays at 97.3% and now carries the overlap note (3 other rows already had notes) |
| 2c | B pronunciation (45 rows) vs stored finalbestclaude | 38 rows identical or within 1e-6. 7 differ: Hindi silence and Hindi white noise now `fallback` (guards; 0.1 s and stationary-envelope reasons), Tamil near-silence now `fallback` (was scored 0.8808), the corrupt WAV and those fallbacks take the median of valid scores (0.0043 shift in neutral value), and three valid Tamil P6 rows differ by 1e-6 to 5e-6 (see below). All Hindi rows equal the stored alternative's (Option C) scores and words. Tamil rows differ from the alternative by design (P6 vs Option C) |
| 2d | B pronunciation words | all `predicted_word` equal on valid rows; the only word changes are the two Hindi rows that became fallbacks (they get the manifest word) |
| 3a | R naturalness (12) | finite on 12. 3.0 fallback with stderr reason on 5 (zero silence, near-silence, 50 ms, corrupt file, missing file). White noise 2.7914, 440 Hz sine 1.6319, hard-clipped DC 3.8972 (not detected), shuffled splice 3.1878, clean Tamil 4.5270 |
| 3b | R speaker (12) | finite on 12; neutral raw -0.278939 with `No comparison` on 5 (silence, near-silence, 50 ms, corrupt, missing); white noise 0.98 raw, clipped DC 4.91 raw (not detected) |
| 3c | R pronunciation (12) | finite on 12. 8 explicit fallbacks: 3 under 0.1 s or silent (Hindi zero, Hindi 50 ms, Tamil near-silence), 2 stationary (Hindi white noise, Tamil 440 Hz sine), 2 unreadable (corrupt, missing), 1 gibberish text (no checkable sound). 4 `ok` (clipped DC, wrong-language audio, splice, clean). Both languages covered, including the Tamil P6 route (rows `02`, `04`, `07`) |
| 4 | Hindi unchanged vs `part4/final-best` Option C (`git archive` 5407a7c), 24 live rows (16 clip rows + 8 word ID) | scores identical on 24/24 (byte equality of the number), all `--details` columns except `route` equal, 24/24 words equal; route = `hindi:optionc` |
| 5 | Tamil P6 vs P6 stored scores (`p6_final_ta_rows.csv`, 16 Kathbath rows) | max abs diff 4.8e-7 (tolerance 1e-3); `check_p6_tamil_cached` on 900 cached rows: max abs diff 3.6e-15, Spearman 1.0 |
| 6 | Tamil snapshot-first: Hugging Face cache emptied, Tamil manifest | exit 1 after 3 s (was about 27 s), message names the model and `--tamil_method optionc`, no scores file, no token read or printed |
| 7 | Degradation to `e31_raw`: 3 rows, no cache, no `.venv_indicf5` | stderr: `[e52] WARNING: Audiobox auxiliary environment unavailable ...`, `[e52->e31_raw] <id> ...` for each affected clip and `2 of 3 clips were scored with e31_raw`; scores equal a plain `--model e31_raw` run (4.5270, 2.7914; the 50 ms clip stays 3.0); exit 0 |
| 8 | Run info (`pron_R.run_info.json`) | records `routing` and `input_guards` (0.1 s, RMS 1e-4, finite, 20 ms envelope std 0.06 and p95-p10 0.15); `--details` keeps `route` |

Deviation from the protocol: item 2c compared valid pronunciation rows to a tolerance of 1e-6; three Tamil P6 rows
(`11_shuffled_splice` 2e-6, `22_overlap_ta_hi_50_50` 5e-6, `wid_ta_1028` 1e-6) differ by 1 to 5 units of the sixth decimal.
These rows are `ok` in both runs, so the cause is floating-point non-determinism in the Tamil models between runs,
not the guards. The live P6 tolerance of the earlier check (1e-3) is met by a large margin; no scoring code was touched.

## Not verified
- Listener agreement, and the full GEN / Blizzard benchmarks with the jitter penalty and trim (not re-run).
- The Hindi IndicConformer not-cached download path (the Hindi model was cached).
- E52 with live UTMOSv2 (package not installed here; the UTMOS substitution was used, as in the stored runs). Update 2026-11-29: UTMOSv2 now installed in a separate environment and usable through `tools/make_utmosv2_cache.py` (see END_TERM_RUNBOOK.md); the stored runs above still used the substitution.
- No cluster run. No private recordings used.

## Observations (limits, not fixed)
- Hard-clipped DC audio and white noise are not detected by the speaker scorer, and the clipped clip also gets a
  naturalness of 3.90 and a pronunciation score; the guards target silence, very short, non-finite and stationary input.
- Overlapping speakers still match the enrolled speaker (97.3%); the new note is a warning only.
