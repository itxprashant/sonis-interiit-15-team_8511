# Appendix A conformance of the Part 4 intervals (updated audit)

Reference implementation: `naturalness/common.py` (`bootstrap_draws`, `ci_from_replicates`), seed 0. "Conforms" means
item-level resampling with those two functions and endpoints at sorted positions 24 and 974. The first audit is
`pronunciation/appendixA/results/appendixA_audit.md`. Numbers are in `results/`.

| Part 4 interval | Before | Now | Where / why |
|---|---|---|---|
| Real-vs-TTS AUC, `exp_e40_aasist.py` (SSL-AASIST DF, 4 corpora, first window) | `auc_ci`, 500 draws, interpolated percentile | **Conforms** (recomputed; endpoints moved by at most 0.02, nothing crosses a decision line) | `naturalness_appendixA.csv`, block `aasist_auc` |
| Same, complete-window subset rows of E40 (first and mean protocol) | same | **Conforms** (recomputed) | block `aasist_auc_subset` |
| ASVspoof 2021 LA sample AUC (E40 port check, 25 + 25 utterances) | same | **Conforms** (recomputed) | block `aasist_asv_sample` |
| E40 Blizzard TTS-system rho and natural>TTS AUC (mean of 6 tests) | Appendix A draws, but `np.percentile` endpoints | **Conforms** (recomputed from the stored per-clip scores) | block `aasist_blizzard` |
| UTMOS22 real-vs-TTS AUC and Blizzard natural>TTS AUC | `exp_e52_test.csv`: e38 draws | **Conforms** (recomputed with items in sorted-id order; endpoints differ from `exp_e52_test.csv` by at most 0.006 because that file resamples in the evaluator's key order, not in sorted-id order) | blocks `utmos22_auc`, `e52_blizzard` |
| e31_raw, E52, UTMOSv2: real-vs-TTS AUC, natural>TTS AUC, GEN | `exp_e52_test.csv`: e38 draws, items in evaluator order | **Conforms except item order; not recomputed.** Per-clip scores of e31_raw and E52 are not stored (only the MMS feature caches and fitted heads; recomputing them is re-scoring). Same expected endpoint shift as the UTMOS22 row (at most about 0.006). Values copied unchanged | block `e52_stored_auc` |
| Blizzard TTS-system Spearman, e31_raw / UTMOS22 / UTMOSv2 / E52 (per test, mean of 6, per language) | `exp_e52_test.csv` | **Conforms**; recomputed from the stored per-system scores, identical to the published intervals to the last digit (systems are sorted by letter, so the order is the sorted-id order) | block `e52_blizzard` |
| `exp_e33_blizzard.py` reference table (e31_raw, e10b_anc0, UTMOS22 per test) | `rng.choice`, 2,000 draws, `nanpercentile`, draws with fewer than 3 distinct systems dropped | **Conforms** (recomputed from `exp_e33_blizzard_systems.csv`, whose scores are rounded to 3 decimals; every point estimate still reproduces). A mean-of-6 interval was added | block `e33_blizzard` |
| `exp_e18_ood.py` real-vs-TTS table (UTMOS, E9, E10b, E17 vs arena / own / MANGO TTS) | `auc_ci` | **Not recomputed.** Missing: per-clip scores of E9, E10b, E17 (the stores hold features, not scores). The UTMOS22 numbers are covered by the exam-TTS recomputation above | `exp_e18_real_vs_tts.csv` |
| `exp_e20_blend.py`, `exp_e23_asr.py`, `exp_e37_nap_ablation.py` AUC intervals | `auc_ci` | **Not recomputed.** Missing: per-clip scores of the blend, ASR-combination and NAP-ablation scorers (only features and ASR arrays are cached) | those CSVs |
| `scoreboard.py` | point estimates only | Nothing to fix (no interval). Its e31_raw and UTMOS22 AUCs equal the `exp_e52_test.csv` ones | |
| S6 TEST, speaker retrieval (`campp_ecapa`, WavLM-SV, two candidates) | speaker-cluster draws (conform, unit = speaker) | **Conforms at item level** (top-1: query clip; EER: verification trial) with the speaker-cluster interval kept beside it and reproduced exactly | `speaker_appendixA.csv`, `speaker_paired_appendixA.csv` |
| S5 never-seen corpora (top-1, EER, three systems) | speaker-cluster | **Conforms at item level**; speaker-cluster kept and reproduced exactly | same |
| S7 TEST and S5 (four-encoder sum) | speaker-cluster | same as S6/S5 for the sum that was run on TEST | same |
| S6/S7 DEV-role intervals, S7 clone diagnostic, cross-recording EER (`eer_x*`), LAHAJA cross-style top-1 | speaker-cluster | **Not recomputed** (the DEV pool, the clone pool and these trial subsets were not exported; DEV is only used for selection and the clone metrics are descriptive) | |
| Already conforming (unchanged): GEN components and gains (E38, E41 to E54), arena pairs (E16, E19, E39), Hindi native reference accuracy (E10), speaker `final.py` evaluation (`evaluate.py` `boot`), pronunciation (`pronunciation/appendixA`) | Appendix A | Conforms | first audit |

## Conclusions that move

* None for the headline naturalness results. e31_raw, E52 and UTMOS22 keep their intervals; AASIST and UTMOS22
  endpoints move in the second decimal at most.
* Speaker, S6 TEST: the paired EER gain of the S6 candidate (ECAPA + ReDimNet2-B6) over `campp_ecapa` is
  -0.0027 with an item interval [-0.0055, -0.0010], which now excludes zero; the speaker-cluster interval
  [-0.0067, 0.0000] still touches it. The top-1 paired differences still include zero at both units, so the adoption
  rule (top-1 lower bound above zero) is still not met and nothing is adopted. S5: the four-encoder sum gains
  +0.010 top-1 on LAHAJA at item level ([0.003, 0.021]); not adoptable on that alone.
* Speaker top-1 / EER of `campp_ecapa` on TEST: the item intervals are narrower than the speaker-cluster ones
  (top-1 0.856 [0.817, 0.896] against [0.760, 0.933]); the gap to WavLM-SV (0.428 [0.378, 0.489]) stays far outside
  both.
