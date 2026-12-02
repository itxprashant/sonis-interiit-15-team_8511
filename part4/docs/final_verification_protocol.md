# Final hybrid verification protocol (written before any live run)

Branch `part4/finalhybrid` (base `part4/finalbestclaude` 0c8efdb, plus the reviewed hybrid patch and four small fixes).
Runs: laptop CPU, `HF_HUB_OFFLINE=1`, every model job under `tools/heavy_lock.py`, one model job at a time, from the
main checkout root (for the untracked caches and the Audiobox environment) with `PYTHONPATH` pinned to the new
worktree and `python -P`, so the code under test is the branch. Outputs go to the git-ignored `outputs/` folder.

## Sets
| id | manifest | rows | criteria |
|---|---|---|---|
| H | hybrid verification set (`outputs/p4_hybrid/{naturalness,pronunciation,speaker}_input.csv`) | 6 / 12 / 4 | all three |
| B | branch comparison (`outputs/p4_branch_comparison/input.csv` for naturalness and speaker, `pron_input.csv` for pronunciation) | 21 / 21 / 45 | all three |
| R | adversarial (`scratch/rubbish_manifest.csv`) | 12 | all three |
| L | live check files of `part4/finalbestclaude` (`pronunciation/tests/live_check_manifest_{hi,ta}.csv`, public Kathbath audio) | 24 + 24 | pronunciation |
| D | degradation: 3 rows of H, run from a folder without the Audiobox environment and without `--aux_cache` | 3 | naturalness |

## Comparisons and tolerances
1. H vs stored hybrid outputs (`outputs/p4_hybrid/*`): naturalness |diff| <= 0.001 (stored hybrid vs alternative was 0.0002);
   pronunciation scores |diff| <= 1e-6 and equal `status` and `predicted_word`; speaker raw score <= 1e-4, match
   probability <= 0.002, equal verdict.
2. B vs stored outputs. Naturalness vs `alternative_e52.csv` (the branch with the same guards): |diff| <= 0.001.
   Speaker vs `finalbestclaude_speaker.csv`: verdict/fallback equal, probability <= 0.01 (stored branch diff was <= 0.009).
   Pronunciation: valid rows vs `finalbestclaude_pron.csv` (Tamil, P6) and `alternative_pron.csv` (Hindi, Option C):
   |diff| <= 1e-6 and equal `predicted_word`. Rows that the guards now reject are expected to differ (they should match the
   alternative's fallback statuses); each such row is listed, none is silently accepted.
3. R: no stored reference. Rule only: every row has a finite score or an explicit documented fallback.
4. L, Hindi: new branch vs a `git archive` of `part4/final-best` (Option C, 5407a7c): score and all `--details` columns except
   `route` equal (scores identical to 1e-6). L, Tamil P6: score vs exp(stored `p6_choice`) in `p6_final_ta_rows.csv`
   within 1e-3 absolute (the earlier live check saw 4.8e-7). Also `check_p6_tamil_cached` (cached study, 24 rows or all
   available) must reproduce the stored P6 scores to floating-point precision.
5. D: stderr must contain the loud degradation message and the scores must equal a plain `--model e31_raw` run (<= 0.001).

## Pass rule
- 0 crashes (every CLI exits 0 and writes one row per manifest row, in order), 0 NaN/inf, every row finite or an
  explicit fallback (naturalness: 3.0 with a stderr line; speaker: neutral raw score with `No comparison`; pronunciation:
  `status` starting `fallback`).
- Every comparison above within tolerance for valid rows; any other difference is reported with a diagnosis, and
  scoring code is not changed to make a check pass.
- Isolated test suite: all collected tests pass; skips are reported with their reason.
- Anything not run is listed as not verified.
