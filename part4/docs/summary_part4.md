# Part 4 summary: Hindi and Tamil TTS evaluator

Part 4 only.

**What it does.** One command scores TTS clips for naturalness, speaker similarity and pronunciation (with minimal-pair word
ID), in Hindi and Tamil, on a laptop CPU, with no cloud service.

**Methods.**
- Naturalness: frozen MMS-300m features with noise and channel directions projected out, ridge heads trained on listener
  ratings plus raw real-speech anchors (`e31_raw`).
- Speaker similarity: CAM++ and ECAPA-TDNN with cohort score normalisation and a calibrated same-speaker probability
  (`campp_ecapa`).
- Pronunciation: forced-CTC log-likelihood ratios against single-contrast rival texts. Hindi uses IndicConformer (Option C) with the mean GOP
  against native recordings as the clip score; Tamil uses a three-model ensemble (P6).

**Results (held-out, 95% bootstrap intervals).**

| Axis | Result | Baseline |
|---|---|---|
| Naturalness | GEN 0.709; real speech above TTS, AUC 0.82 to 0.95 | UTMOS22 GEN 0.412, AUC 0.05 to 0.24 |
| Naturalness, Blizzard ranking | rho -0.28 [-0.66, 0.09] (not significant) | UTMOS22 +0.43 [0.07, 0.69] |
| Speaker similarity | top-1 0.856 [0.817, 0.896]; EER 1.94% | WavLM-SV top-1 0.428; EER 7.2% |
| Pronunciation, Hindi | listener Spearman +0.22 [+0.01, +0.41] (one listener, 100 clips); one-error AUC 0.733 text / 0.533 spoken errors; word ID 0.940 | IndicConformer GOP mean: +0.05 [-0.16, +0.26]; 0.801 / 0.581 |
| Pronunciation, Tamil | one-error AUC 0.928 [0.904, 0.952]; word ID 0.841 | old scorer 0.666; 0.841 |

**Compute.** 6.43 A100 GPU-hours and 62.9 laptop CPU hours for all Part 4 work. Scoring one 10 s clip on a laptop CPU takes
0.8 to 1.2 s for naturalness, speaker similarity and Hindi pronunciation, and 13 s for Tamil. 13.3 h of listener-rated audio
and up to 27.8 h of native speech were used.

**Honest limits.** Our naturalness scorer does not rank Blizzard systems better than UTMOS22. The Hindi/Tamil pronunciation
routing was chosen on Kathbath test data (real speech, not TTS). The `E52` upgrade is within noise and costs about 28 s per clip (UTMOSv2), so `e31_raw` is the headline (pre-declared experiment E55: no candidate passed the adoption rule). There is no listener-rated end-to-end
benchmark of the full evaluator. The shipped Hindi pronunciation score follows one listener's ratings better than the
baseline but detects a single spoken error worse (0.533 vs 0.581); the Tamil score has no listener check. Overlapping speakers still match the enrolled voice.

**Where to look.** `docs/report_part4.md`, `docs/compute_and_pareto.md`, `scoring/appendixA/`, `pronunciation/appendixA/`,
`docs/END_TERM_RUNBOOK.md`.
