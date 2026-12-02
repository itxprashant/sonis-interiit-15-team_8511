# Part 2 optional directions: automatic measurements

Made 2026-12-02 12:33 by `python -m src.evaluation.optional_claims report`. **Every number here is an automatic measure; no human listening test was run.** Each cell: mean [95 % CI], PS Appendix A item bootstrap (1,000 replicates, seed 0); a paired difference is the bootstrap of the per-item differences over the items both sides have; n = items. CER: openai/whisper-large-v3 with the language forced, PS normalisation (lower is better). Speaker similarity: microsoft/wavlm-base-plus-sv cosine to the ORIGINAL enrollment clip. Part 4 tools: the final Part 4 evaluator's optional-direction modules (delivery, conversational), run unchanged.

## Claim 1: conversational from narration

Items: the Hindi- and Tamil-target items of the 720-item v4b evaluation set (12 enrollees x 10 sentences per target language), existing outputs (no new generation). Measure: Part 4 `conversational` = calibrated P(conversational) (read vs extempore classifier on full audio + word timing; 50/50 prior) and its words-blind `delivery` variant (audio low-passed at 400 Hz). Empty for clips with fewer than 4 words.

Systems: `c1_final` = final system (the shipped round-2 GOP-loss adapter); `c1_zero_shot` = zero-shot baseline

### P(conversational)

| lang | system | n | mean [95 % CI] | final - this system, paired [95 % CI] (n) | this system - pre-conversational, paired [95 % CI] (n) |
|---|---|---|---|---|---|
| hi | c1_final | 120 | 0.545 [0.491, 0.597] | - | - |
| hi | c1_zero_shot | 120 | 0.709 [0.656, 0.760] | -0.164 [-0.211, -0.118] (120) | - |
| ta | c1_final | 120 | 0.440 [0.376, 0.499] | - | - |
| ta | c1_zero_shot | 120 | 0.536 [0.470, 0.600] | -0.096 [-0.170, -0.023] (120) | - |

### words-blind P(conversational)

| lang | system | n | mean [95 % CI] | final - this system, paired [95 % CI] (n) | this system - pre-conversational, paired [95 % CI] (n) |
|---|---|---|---|---|---|
| hi | c1_final | 120 | 0.457 [0.419, 0.500] | - | - |
| hi | c1_zero_shot | 120 | 0.532 [0.489, 0.574] | -0.075 [-0.112, -0.037] (120) | - |
| ta | c1_final | 120 | 0.494 [0.444, 0.546] | - | - |
| ta | c1_zero_shot | 120 | 0.457 [0.405, 0.508] | +0.037 [-0.016, +0.087] (120) | - |

### words per minute (conversational tool)

| lang | system | n | mean [95 % CI] | final - this system, paired [95 % CI] (n) | this system - pre-conversational, paired [95 % CI] (n) |
|---|---|---|---|---|---|
| hi | c1_final | 120 | 158.9 [149.3, 168.2] | - | - |
| hi | c1_zero_shot | 120 | 169.5 [159.3, 179.1] | -10.6 [-15.0, -6.5] (120) | - |
| ta | c1_final | 120 | 116.8 [111.7, 122.7] | - | - |
| ta | c1_zero_shot | 120 | 108.5 [102.4, 115.1] | +8.3 [+5.0, +11.5] (120) | - |

### CER

| lang | system | n | mean [95 % CI] | final - this system, paired [95 % CI] (n) | this system - pre-conversational, paired [95 % CI] (n) |
|---|---|---|---|---|---|
| hi | c1_final | 120 | 0.093 [0.078, 0.109] | - | - |
| hi | c1_zero_shot | 120 | 0.117 [0.101, 0.134] | -0.024 [-0.040, -0.006] (120) | - |
| ta | c1_final | 120 | 0.147 [0.121, 0.176] | - | - |
| ta | c1_zero_shot | 120 | 0.152 [0.130, 0.176] | -0.005 [-0.026, +0.018] (120) | - |

### WavLM-SV cosine

| lang | system | n | mean [95 % CI] | final - this system, paired [95 % CI] (n) | this system - pre-conversational, paired [95 % CI] (n) |
|---|---|---|---|---|---|
| hi | c1_final | 120 | 0.951 [0.946, 0.956] | - | - |
| hi | c1_zero_shot | 120 | 0.959 [0.954, 0.963] | -0.008 [-0.013, -0.003] (120) | - |
| ta | c1_final | 120 | 0.946 [0.941, 0.951] | - | - |
| ta | c1_zero_shot | 120 | 0.957 [0.953, 0.961] | -0.011 [-0.015, -0.007] (120) | - |

## Claim 2: pitch-only questions, particles and fillers

Items: results/optional/sentences.csv (hand-written for this measurement): 40 Hindi + 40 Tamil pairs of the same words as a statement (".") and a question ("?") with no question word, and 20 + 20 sentences with particles / fillers (Hindi na, ji, haan ji, accha; Tamil -nga, sari, aamaa, appadiyaa, aiyo). One output per sentence; enrollees (the 12 v4b enrollees: 4 Hindi, 4 Tamil, 4 English) assigned round-robin, both forms of a pair with the same enrollee. Systems: `c2_final` = the final system; `c2_zero_shot` = the zero-shot baseline.

Question marking: Part 4 delivery `ends_high` (final pitch rise above the evaluator's per-language threshold, 0.81 st Hindi / 0.96 st Tamil) and `final_rise_st` (median F0 of the last 0.2 s of voicing minus the 10th percentile of the 0.5 s before, semitones). The evaluator validates this as a moderate signal (AUC 0.74 Hindi / 0.87 Tamil for a +6 st rise; 40 % / 22 % of real statements flagged as rising).

| lang | system | rise rate on "?" | rise rate on "." | paired "?" - "." (pairs) | mean rise "?" - "." (st) |
|---|---|---|---|---|---|
| hi | c2_final | 0.400 [0.250, 0.550] (n 40) | 0.525 [0.350, 0.675] (n 40) | -0.125 [-0.275, +0.050] (40) | -0.09 [-0.85, +0.80] (40) |
| hi | c2_zero_shot | 0.550 [0.400, 0.700] (n 40) | 0.256 [0.128, 0.410] (n 39) | +0.308 [+0.103, +0.513] (39) | +0.92 [-1.56, +3.01] (39) |
| ta | c2_final | 0.200 [0.075, 0.325] (n 40) | 0.475 [0.325, 0.625] (n 40) | -0.275 [-0.475, -0.075] (40) | -1.14 [-3.08, +0.78] (40) |
| ta | c2_zero_shot | 0.500 [0.350, 0.650] (n 40) | 0.275 [0.150, 0.400] (n 40) | +0.225 [+0.000, +0.450] (40) | -0.25 [-2.78, +2.06] (40) |

Final minus zero-shot baseline, difference of the paired question-statement differences over the same pairs:

| lang | rise-rate difference | rise (st) difference |
|---|---|---|
| hi | -0.436 [-0.667, -0.205] (39) | -1.06 [-3.23, +1.06] (39) |
| ta | -0.500 [-0.775, -0.200] (40) | -0.89 [-3.58, +1.92] (40) |

### Intelligibility and speaker similarity on the claim 2 sentences

| lang | subset | measure | final | zero-shot | final - zero-shot, paired |
|---|---|---|---|---|---|
| hi | statements | cer | 0.058 [0.033, 0.086] (n 40) | 0.065 [0.041, 0.092] (n 40) | -0.007 [-0.028, +0.010] (40) |
| hi | statements | sim | 0.927 [0.914, 0.938] (n 40) | 0.932 [0.922, 0.940] (n 40) | -0.005 [-0.015, +0.007] (40) |
| hi | questions | cer | 0.055 [0.031, 0.081] (n 40) | 0.064 [0.036, 0.095] (n 40) | -0.009 [-0.032, +0.012] (40) |
| hi | questions | sim | 0.931 [0.921, 0.939] (n 40) | 0.937 [0.930, 0.944] (n 40) | -0.007 [-0.015, +0.001] (40) |
| hi | particles / fillers | cer | 0.030 [0.014, 0.051] (n 20) | 0.061 [0.035, 0.088] (n 20) | -0.031 [-0.050, -0.014] (20) |
| hi | particles / fillers | sim | 0.930 [0.911, 0.948] (n 20) | 0.935 [0.923, 0.946] (n 20) | -0.005 [-0.023, +0.010] (20) |
| hi | all | cer | 0.051 [0.037, 0.066] (n 100) | 0.064 [0.047, 0.080] (n 100) | -0.013 [-0.026, +0.000] (100) |
| hi | all | sim | 0.929 [0.922, 0.936] (n 100) | 0.935 [0.930, 0.940] (n 100) | -0.006 [-0.012, +0.000] (100) |
| ta | statements | cer | 0.087 [0.058, 0.120] (n 40) | 0.127 [0.085, 0.173] (n 40) | -0.040 [-0.077, -0.008] (40) |
| ta | statements | sim | 0.926 [0.910, 0.938] (n 40) | 0.937 [0.926, 0.946] (n 40) | -0.011 [-0.027, +0.004] (40) |
| ta | questions | cer | 0.111 [0.072, 0.156] (n 40) | 0.138 [0.100, 0.179] (n 40) | -0.027 [-0.068, +0.017] (40) |
| ta | questions | sim | 0.937 [0.928, 0.945] (n 40) | 0.943 [0.935, 0.950] (n 40) | -0.006 [-0.013, +0.001] (40) |
| ta | particles / fillers | cer | 0.089 [0.048, 0.143] (n 20) | 0.138 [0.087, 0.193] (n 20) | -0.049 [-0.113, +0.007] (20) |
| ta | particles / fillers | sim | 0.924 [0.899, 0.943] (n 20) | 0.930 [0.914, 0.942] (n 20) | -0.006 [-0.028, +0.015] (20) |
| ta | all | cer | 0.097 [0.075, 0.118] (n 100) | 0.133 [0.109, 0.158] (n 100) | -0.036 [-0.060, -0.011] (100) |
| ta | all | sim | 0.930 [0.921, 0.937] (n 100) | 0.938 [0.931, 0.944] (n 100) | -0.008 [-0.016, +0.000] (100) |

## Claim 3: pace control (`--speed`)

Items: 20 v4b items per target language (Hindi, Tamil, English; PS Appendix A selection with seed 0), generated by the final system at --speed 0.8, 1.0 (the evaluated system) and 1.25; same keys, so the same seeds. Pace: Part 4 delivery articulation rate (syllables per second of active speech, Hindi / Tamil). The pace ratio vs 1.0 is per item active-speech seconds at 1.0 / active-speech seconds at the speed (the same text, so it equals the articulation-rate ratio; available for English too, where the evaluator has no syllable counter). Pace label vs native read speech (Hindi p10/p90 4.65/7.40, Tamil 4.40/7.23 syl/s).

| lang | speed | n | articulation rate (syl/s) | pace ratio vs 1.0 | share labelled slow / normal / fast | CER | CER - 1.0 (paired) | WavLM-SV | WavLM-SV - 1.0 (paired) |
|---|---|---|---|---|---|---|---|---|---|
| hi | 0.8 | 20 | 5.19 [4.72, 5.71] | 0.893 [0.853, 0.933] | 0.30 / 0.65 / 0.05 | 0.097 [0.056, 0.149] | +0.007 [-0.049, +0.065] | 0.947 [0.933, 0.960] | -0.002 [-0.012, +0.007] |
| hi | 1.0 | 20 | 5.88 [5.30, 6.51] | 1.000 [1.000, 1.000] | 0.15 / 0.65 / 0.20 | 0.090 [0.048, 0.148] | - | 0.949 [0.937, 0.961] | - |
| hi | 1.25 | 20 | 6.91 [6.18, 7.60] | 1.179 [1.136, 1.217] | 0.10 / 0.60 / 0.30 | 0.105 [0.061, 0.161] | +0.015 [+0.002, +0.029] | 0.953 [0.944, 0.961] | +0.004 [-0.002, +0.011] |
| ta | 0.8 | 20 | 5.14 [4.68, 5.55] | 0.904 [0.854, 0.955] | 0.25 / 0.75 / 0.00 | 0.159 [0.071, 0.296] | +0.043 [-0.055, +0.219] | 0.945 [0.934, 0.956] | +0.004 [-0.005, +0.012] |
| ta | 1.0 | 20 | 5.72 [5.18, 6.21] | 1.000 [1.000, 1.000] | 0.20 / 0.70 / 0.10 | 0.116 [0.071, 0.175] | - | 0.941 [0.932, 0.951] | - |
| ta | 1.25 | 20 | 6.73 [6.11, 7.31] | 1.181 [1.135, 1.219] | 0.05 / 0.65 / 0.30 | 0.102 [0.076, 0.133] | -0.014 [-0.054, +0.014] | 0.938 [0.923, 0.953] | -0.003 [-0.015, +0.006] |
| en | 0.8 | 20 | - | 0.894 [0.857, 0.937] | - | 0.005 [0.001, 0.008] | -0.007 [-0.020, +0.003] | 0.941 [0.924, 0.957] | -0.003 [-0.014, +0.006] |
| en | 1.0 | 20 | - | 1.000 [1.000, 1.000] | - | 0.011 [0.002, 0.024] | - | 0.945 [0.932, 0.956] | - |
| en | 1.25 | 20 | - | 1.248 [1.221, 1.274] | - | 0.006 [0.001, 0.015] | -0.005 [-0.018, +0.007] | 0.947 [0.931, 0.958] | +0.002 [-0.007, +0.010] |

