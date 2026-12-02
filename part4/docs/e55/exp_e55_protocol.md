# E55 protocol: which naturalness scorer is the Part 4 headline? (written before any TEST number is computed)

Script: `naturalness/exp_e55_choose.py` (stages `dev`, then `test`). Everything uses cached features only; no model is
run, no retraining. Language-specific E51Model fits (speaker/splice classifiers, norms) are the ones E52 already uses.

## Candidates (per clip, per language L in {hi, ta})
- A  e31_raw: `ze` (z-score of e31_raw on DEV arena TTS), i.e. `score_parts({}, P)`.
- B  E52 as saved: `E51Model.score_parts(chosen_cfg[L], P)` with the cached UTMOSv2 values (`data/cache/e41_scores.npz`).
- C  E52 with `z_u2 := z_ut` (what ships when UTMOSv2 is absent; the speaker classifier does not use u2 so only the
     mod / degraded-rank terms change).
- D  equal-weight mean of A and B, each first standardised per language on the DEV arena-train TTS clips of L.
- E  gate-only variant. The gate alone (gc_v4 / clean-human tier) with an identity inside-tier score is exactly A (checked
     numerically and reported), so E is defined as gate + clean-human tier + the NON-UTMOS refinement only:
     `w_deg = max(w_pq, w_spl)`, `s_deg = ze - sp * clip(0.8 - p_cont, 0, 1)`, `s_tts = (1-w_deg) ze + w_deg s_deg`,
     then the same `pr`/`gc` mixing as E52. `pq_thr` and `sp` are E52's DEV-chosen values (no new selection); no UTMOS22,
     UTMOSv2 term (note `pr` still contains the UTMOS22 reference sigmoid, as in E52).
- F  declared blend: one-parameter UTMOS22 blend inside the gated TTS tier only:
     `s = gc * (pr ze + (1-pr) ((1-w) ze + w z_ut)) + (1-gc) ze`, w in {0.1, 0.2, 0.3, 0.5} chosen on DEV (below);
     if no w beats A on DEV under the conservation constraints, w = 0 and F is reported as identical to A.

## DEV selection (only F has a free parameter; B/C use E52's saved DEV choice)
DEV5 per language = mean of arena_dev (SpeechArena train shards pair accuracy), real_dev (AUC real DEV speech > arena
TTS), mango_dev ((1+Kendall)/2 vs MOS), studio_dev (AUC MANGO REF > MANGO TTS, DEV sentences), spl_dev (AUC REF >
spliced REF), as E52. F's w = argmax DEV5 among w with the E52 conservation constraints relative to A (real_dev >=
A - 0.015, studio_dev >= A - 0.05, arena_dev >= A - 0.015, spl_dev >= 0.90). The noise gate is NOT used for selection
(it uses MANGO noisy-subset sentences that are also TEST sentences); it is only part of rule (iii). DEV5 and the DEV
components with intervals and paired differences vs A are reported for every candidate.

## TEST (scored once, after DEV is frozen in `results/exp_e55_dev.json`)
Metrics exactly as `exp_e52_principled.stage_test` (same bootstrap tags `e38/test/...`, so A and B reproduce
`exp_e52_test.csv`): arena hi/ta, real-vs-exam-TTS AUC (kathbath_hi, lahaja_hi, vaani_hi_hi, kathbath_ta), real_mean,
GEN = mean(arena_hi, arena_ta, real_mean), Blizzard TTS-system Spearman and natural-vs-TTS AUC, MANGO clean-all and
noisy Spearman, noise checks. Intervals: Appendix A (`bootstrap_draws`, 1000 replicates, ci_from_replicates positions
24 / 974), item-level units; candidate-minus-A differences use the same draws. Per-clip scores for every candidate on
every DEV and TEST set go to `results/exp_e55_scores_<candidate>.csv` (clip_id, set, language, score).
Reproduction check: A and B point estimates vs `results/exp_e52_test.csv`, differences <= 0.006 acceptable, any larger
reported.

## Decision rule (fixed now; the headline stays A unless a candidate passes ALL of)
 (i)  paired-bootstrap GEN difference vs A has a 95% CI that excludes zero (lower endpoint > 0);
 (ii) no regression larger than 0.02 (candidate - A < -0.02) on arena_hi, arena_ta, real_mean, mango_clean_all_hi/ta,
      mango_noisy_hi/ta (Spearman);
 (iii) noise_ok (E52's shift <= A + 0.10 SD, noisy Spearman >= A - 0.05, deployed and LOSO, both languages).
If several pass, take the one with the largest GEN gain whose cost is lowest among those within 0.005 of the best; report
cost per 10 s clip (docs numbers: e31_raw 1.18 s, UTMOS22 1.13 s, Audiobox 1.93 s, UTMOSv2 5 folds 24.2 s, DSP features
not separately timed in the docs; E52 total as quoted ~28 s). If none passes, A is the headline (cheapest, reproducible).
TEST is not used to choose anything.
