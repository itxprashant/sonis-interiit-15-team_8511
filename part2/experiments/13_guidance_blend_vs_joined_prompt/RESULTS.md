# Results — blend vs joined prompt

Predicted / automatic measures only (WavLM-SV and Whisper-large-v3 = PS tools; ECAPA; UTMOSv2 predicted MOS; MMS-LID;
Part 4 evaluator scores = predicted). No human listening test is reported here; the team listened to the folders.

## 1. Listening set, base models (`results/listen_set_summary.csv`, n = 15 per target language)
| system | WavLM-SV hi / ta / en / bho | Whisper CER hi / ta / en / bho | UTMOSv2 hi / ta / en / bho |
|---|---|---|---|
| zero-shot | 0.961 / 0.951 / 0.964 / 0.952 | 0.127 / 0.121 / 0.010 / 0.238 | 2.47 / 2.72 / 2.65 / 2.80 |
| joined prompt | 0.966 / 0.940 / 0.948 / 0.960 | 0.121 / 0.144 / 0.016 / 0.202 | 2.62 / 2.64 / 2.74 / 2.58 |
| blend lambda 0.33 | 0.969 / 0.942 / 0.955 / 0.960 | 0.137 / 0.135 / 0.001 / 0.209 | 2.68 / 2.70 / 2.71 / 2.60 |
| blend lambda 0.5 | 0.967 / 0.934 / 0.958 / 0.961 | 0.128 / 0.148 / 0.018 / 0.208 | 2.63 / 2.79 / 2.79 / 2.70 |
| anchor only (lambda 1) | 0.964 / 0.935 / 0.950 / 0.952 | 0.122 / 0.156 / 0.008 / 0.225 | 2.50 / 2.67 / 2.77 / 2.61 |

Means of 15 items per cell; no CIs (too few items to separate the variants).

## 2. Paired on v4b, all 720 items (A - B; PS Appendix A bootstrap, seed 0; `results/paired_blend_vs_join.csv`)
| comparison | WavLM-SV | ECAPA | Whisper CER | main-ASR CER | UTMOSv2 |
|---|---|---|---|---|---|
| base models: blend (S2b) - joined (S2) | +0.0004 [-0.0009, +0.0017] | +0.0002 [-0.0034, +0.0039] | -0.0208 [-0.0272, -0.0151] | -0.0130 [-0.0167, -0.0100] | +0.046 [+0.019, +0.073] |
| trained A-nn: blend (S7) - joined (S7j) | -0.0011 [-0.0027, +0.0004] | -0.0255 [-0.0296, -0.0214] | -0.0100 [-0.0173, -0.0035] | -0.0046 [-0.0076, -0.0020] | +0.012 [-0.019, +0.043] |

Trained A-nn, blend minus joined, per language (from `10_codebook_trained_cascade_arms/results/analysis_paired_trained_2026-11-29.md`):
Part 4 speaker similarity (predicted) hi -0.361 [-0.505, -0.223], ta -0.528 [-0.684, -0.388]; Part 4 pronunciation hi
+0.028 [+0.002, +0.058]; Bhojpuri Whisper CER -0.020 [-0.033, -0.010]; English Whisper CER -0.009 [-0.023, -0.001].
