# E56 protocol: formal paired evaluation of E53 and E54 against e31_raw (written before any E56 number is computed)

Script: `naturalness/exp_e56_eval.py`. Cached features only; no model is run, nothing is retrained or re-selected.

## Honesty statement
- The point estimates of E53 and E54 on TEST were already published earlier (`results/exp_e53_test.csv`,
  `results/exp_e54_test.csv`). This run is therefore a formal re-evaluation with paired intervals under the E55 protocol,
  NOT a blind test. Its outcome cannot be presented as unseen-data confirmation.
- Hyperparameters are the saved DEV-chosen ones (`results/exp_e53_chosen.json`, `results/exp_e54_chosen.json`; E52's
  `exp_e52_chosen.json` for B). Nothing is re-selected.

## Candidates
- A  e31_raw (`ze`), same scoring path as E55.
- B  E52 as saved (E55's B). Table values are read from `results/exp_e55_test.csv`; its per-draw replicates are rebuilt with
     the identical code only to form the paired differences G-B and H-B on the same draws, and checked against the CSV.
- G  E53 as saved (`E53Model.score_parts(chosen_cfg[L])`).
- H  E54 as saved (`E54Model.score_parts(chosen_cfg[L])`).

## Metrics, sets, intervals
Identical to E55 `stage_test`: same sets, same metrics, same bootstrap tags (`bootstrap_draws(0, "e38/test/<tag>", n)`),
1000 replicates, `ci_from_replicates`; candidate-minus-A (and minus-B) differences use the same draws. Per-clip scores go to
`results/exp_e56_scores_{G_E53,H_E54}.csv` (clip_id, set, language, score), same format as E55.

## Adoption rule (unchanged E55 rule)
A candidate is adopted over A only if ALL hold:
 (i)  paired GEN gain vs A has a 95% CI excluding zero (lower endpoint > 0);
 (ii) no regression larger than 0.02 (candidate - A < -0.02) on SpeechArena hi, SpeechArena ta, real-vs-TTS mean,
      MANGO clean (hi, ta) and MANGO noisy (hi, ta);
 (iii) noise_ok true (shift <= A + SHIFT_TOL, noisy Spearman >= A - NOISY_TOL, deployed and LOSO, both languages).
Otherwise e31_raw stays the headline.

## Checks
- A reproduces E55's A scores (per clip) and `exp_e55_test.csv` values; B replicates reproduce `exp_e55_test.csv`.
- G and H reproduce `exp_e53_test.csv` ("E53 chosen") and `exp_e54_test.csv` ("E54 chosen"); max abs difference <= 0.006
  acceptable, any larger reported.

## Cost
Documented numbers only (e31_raw 1.18 s, UTMOS22 1.13 s, Audiobox 1.93 s, UTMOSv2 5 folds 24.2 s per 10 s clip). Components
without a recorded time or parameter count are reported as "not measured". A laptop timing is attempted only if the
`time_models.py` timing protocol exists in the repository.
