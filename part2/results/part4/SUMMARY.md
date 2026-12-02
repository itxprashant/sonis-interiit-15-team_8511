# Part 2 outputs scored by the FINAL Part 4 evaluator (Hindi and Tamil items)

Made 2026-12-02 13:11:23 with the same measures, bootstrap and settings as `src/evaluation/part4_metrics.py` (the team's development runner of it). Evaluator: the team's frozen Part 4 evaluator (part4/), run unchanged: the pronunciation measures with its final version, every other measure with code identical to it. Items: the Hindi- and Tamil-target items of the 720-item v4b evaluation set (120 + 120 per system; 12 enrollees x 10 sentences per target language). Speaker-similarity reference = the item's enrollment clip.

**Naturalness numbers (e31_raw, E52, UTMOS22) are PREDICTED MOS from automatic models, not human MOS; no listening test was run.** Conversational / delivery scores are model outputs, not listener judgements.

Each cell: mean, 95 % CI over items (PS Appendix A bootstrap: SHA-256 draws, 1,000 replicates, seed 0, positions 24/974). Paired columns: mean of (system - reference) over the same items, identical draws for every system pair; **bold better** / *italic worse* = CI excludes 0 (for measures with a direction). Many cells are tested: expect about one false 'significant' cell in 20.

Systems:
- `zero_shot`: the declared PS Part 2 baseline (base OmniVoice cloning the enrollment), frozen baseline command; per-item scores `zero_shot/per_item.csv` (evaluation.zip) (sha256 4b6042b08a93), n = 240
- `final_submitted`: the final system, submitted batch inference command; per-item scores `final_submitted/per_item.csv` (evaluation.zip) (sha256 2cc2a4792e4a), n = 240
- `voice_gain_baseline_submitted`: the Part 1 voice-gain baseline: the final chosen Part 2 system trained with the Part 1 baseline manifest (the PS 7-step recipe, about 23 h of Bhojpuri) instead of the full Part 1 pipeline manifest, as the problem statement prescribes; same command; per-item scores `voice_gain_baseline_submitted/per_item.csv` (evaluation.zip) (sha256 d7c60ae67f71), n = 240
- `final_previous`: the final system before the prompt-text fix (same weights and command otherwise); per-item scores `final_previous/per_item.csv` (evaluation.zip) (sha256 134db0f095bd), n = 240

## Naturalness e31_raw (headline; predicted MOS 1-5, not human MOS)

| lang | system | n | mean [95 % CI] | vs zero_shot (paired diff [CI]) | vs final_previous (paired diff [CI]) | vs voice_gain_baseline_submitted (paired diff [CI]) |
|---|---|---|---|---|---|---|
| hi | zero_shot | 120 | 4.132 [4.107, 4.156] | - | **+0.059 [+0.038, +0.080] better** | **+0.066 [+0.044, +0.087] better** |
| hi | final_submitted | 120 | 4.100 [4.075, 4.126] | *-0.032 [-0.052, -0.012] worse* | **+0.027 [+0.008, +0.044] better** | **+0.034 [+0.018, +0.049] better** |
| hi | voice_gain_baseline_submitted | 120 | 4.066 [4.041, 4.094] | *-0.066 [-0.087, -0.045] worse* | -0.007 [-0.025, +0.011] | - |
| hi | final_previous | 120 | 4.073 [4.048, 4.096] | *-0.059 [-0.080, -0.038] worse* | - | +0.007 [-0.011, +0.025] |
| ta | zero_shot | 120 | 3.933 [3.895, 3.965] | - | **+0.123 [+0.084, +0.163] better** | **+0.106 [+0.074, +0.138] better** |
| ta | final_submitted | 120 | 3.848 [3.801, 3.892] | *-0.085 [-0.120, -0.050] worse* | **+0.038 [+0.006, +0.070] better** | +0.021 [-0.004, +0.044] |
| ta | voice_gain_baseline_submitted | 120 | 3.827 [3.779, 3.874] | *-0.106 [-0.138, -0.074] worse* | +0.017 [-0.013, +0.050] | - |
| ta | final_previous | 120 | 3.810 [3.762, 3.861] | *-0.123 [-0.164, -0.085] worse* | - | -0.017 [-0.050, +0.013] |

## Naturalness E52 (supplementary; predicted MOS 1-5, not human MOS)

| lang | system | n | mean [95 % CI] | vs zero_shot (paired diff [CI]) | vs final_previous (paired diff [CI]) | vs voice_gain_baseline_submitted (paired diff [CI]) |
|---|---|---|---|---|---|---|
| hi | zero_shot | 120 | 4.069 [4.037, 4.098] | - | **+0.247 [+0.195, +0.296] better** | **+0.234 [+0.182, +0.286] better** |
| hi | final_submitted | 120 | 3.839 [3.794, 3.880] | *-0.230 [-0.279, -0.182] worse* | +0.017 [-0.025, +0.060] | +0.004 [-0.036, +0.042] |
| hi | voice_gain_baseline_submitted | 120 | 3.835 [3.787, 3.882] | *-0.234 [-0.287, -0.183] worse* | +0.013 [-0.026, +0.056] | - |
| hi | final_previous | 120 | 3.823 [3.779, 3.867] | *-0.247 [-0.297, -0.195] worse* | - | -0.013 [-0.056, +0.026] |
| ta | zero_shot | 120 | 3.921 [3.884, 3.958] | - | **+0.152 [+0.107, +0.197] better** | **+0.126 [+0.093, +0.161] better** |
| ta | final_submitted | 120 | 3.808 [3.764, 3.853] | *-0.114 [-0.151, -0.078] worse* | **+0.038 [+0.003, +0.070] better** | +0.013 [-0.015, +0.040] |
| ta | voice_gain_baseline_submitted | 120 | 3.795 [3.751, 3.839] | *-0.126 [-0.161, -0.093] worse* | +0.026 [-0.004, +0.055] | - |
| ta | final_previous | 120 | 3.769 [3.725, 3.816] | *-0.152 [-0.197, -0.107] worse* | - | -0.026 [-0.056, +0.003] |

## Speaker similarity campp_ecapa (AS-norm score)

| lang | system | n | mean [95 % CI] | vs zero_shot (paired diff [CI]) | vs final_previous (paired diff [CI]) | vs voice_gain_baseline_submitted (paired diff [CI]) |
|---|---|---|---|---|---|---|
| hi | zero_shot | 120 | 6.973 [6.770, 7.172] | - | **+0.644 [+0.495, +0.798] better** | **+0.772 [+0.603, +0.944] better** |
| hi | final_submitted | 120 | 6.290 [6.088, 6.491] | *-0.683 [-0.856, -0.520] worse* | -0.039 [-0.152, +0.062] | +0.090 [-0.028, +0.204] |
| hi | voice_gain_baseline_submitted | 120 | 6.201 [5.988, 6.434] | *-0.772 [-0.946, -0.604] worse* | -0.128 [-0.248, +0.002] | - |
| hi | final_previous | 120 | 6.329 [6.141, 6.493] | *-0.644 [-0.799, -0.496] worse* | - | +0.128 [-0.002, +0.247] |
| ta | zero_shot | 120 | 6.694 [6.541, 6.857] | - | **+0.936 [+0.751, +1.125] better** | **+0.607 [+0.450, +0.784] better** |
| ta | final_submitted | 120 | 6.004 [5.792, 6.195] | *-0.690 [-0.867, -0.516] worse* | **+0.246 [+0.082, +0.438] better** | -0.083 [-0.204, +0.045] |
| ta | voice_gain_baseline_submitted | 120 | 6.087 [5.897, 6.272] | *-0.607 [-0.784, -0.452] worse* | **+0.330 [+0.172, +0.505] better** | - |
| ta | final_previous | 120 | 5.758 [5.577, 5.961] | *-0.936 [-1.131, -0.751] worse* | - | *-0.330 [-0.506, -0.172] worse* |

## Speaker similarity campp_ecapa p_same (calibrated match probability)

| lang | system | n | mean [95 % CI] | vs zero_shot (paired diff [CI]) | vs final_previous (paired diff [CI]) | vs voice_gain_baseline_submitted (paired diff [CI]) |
|---|---|---|---|---|---|---|
| hi | zero_shot | 120 | 0.999 [0.999, 1.000] | - | **+0.001 [+0.000, +0.003] better** | **+0.012 [+0.001, +0.025] better** |
| hi | final_submitted | 120 | 0.996 [0.991, 0.998] | *-0.004 [-0.008, -0.001] worse* | *-0.002 [-0.006, -0.000] worse* | +0.008 [-0.000, +0.018] |
| hi | voice_gain_baseline_submitted | 120 | 0.987 [0.972, 0.997] | *-0.012 [-0.025, -0.001] worse* | *-0.011 [-0.023, -0.000] worse* | - |
| hi | final_previous | 120 | 0.998 [0.997, 0.999] | *-0.001 [-0.003, -0.000] worse* | - | **+0.011 [+0.000, +0.023] better** |
| ta | zero_shot | 120 | 1.000 [1.000, 1.000] | - | **+0.006 [+0.002, +0.013] better** | **+0.004 [+0.001, +0.011] better** |
| ta | final_submitted | 120 | 0.995 [0.990, 0.998] | *-0.005 [-0.010, -0.002] worse* | +0.001 [-0.005, +0.007] | -0.001 [-0.006, +0.005] |
| ta | voice_gain_baseline_submitted | 120 | 0.995 [0.989, 0.999] | *-0.004 [-0.011, -0.001] worse* | +0.002 [-0.003, +0.008] | - |
| ta | final_previous | 120 | 0.994 [0.987, 0.998] | *-0.006 [-0.013, -0.002] worse* | - | -0.002 [-0.008, +0.003] |

## Share of clips with campp_ecapa verdict 'same' (p_same >= 0.6)

| lang | system | n | mean [95 % CI] | vs zero_shot (paired diff [CI]) | vs final_previous (paired diff [CI]) | vs voice_gain_baseline_submitted (paired diff [CI]) |
|---|---|---|---|---|---|---|
| hi | zero_shot | 120 | 1.000 [1.000, 1.000] | - | +0.000 [+0.000, +0.000] | +0.017 [+0.000, +0.042] |
| hi | final_submitted | 120 | 1.000 [1.000, 1.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.017 [+0.000, +0.042] |
| hi | voice_gain_baseline_submitted | 120 | 0.983 [0.958, 1.000] | -0.017 [-0.042, +0.000] | -0.017 [-0.042, +0.000] | - |
| hi | final_previous | 120 | 1.000 [1.000, 1.000] | +0.000 [+0.000, +0.000] | - | +0.017 [+0.000, +0.042] |
| ta | zero_shot | 120 | 1.000 [1.000, 1.000] | - | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| ta | final_submitted | 120 | 1.000 [1.000, 1.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| ta | voice_gain_baseline_submitted | 120 | 1.000 [1.000, 1.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | - |
| ta | final_previous | 120 | 1.000 [1.000, 1.000] | +0.000 [+0.000, +0.000] | - | +0.000 [+0.000, +0.000] |

## Pronunciation (Hindi option C IndicConformer; Tamil P6) [0, 1]

| lang | system | n | mean [95 % CI] | vs zero_shot (paired diff [CI]) | vs final_previous (paired diff [CI]) | vs voice_gain_baseline_submitted (paired diff [CI]) |
|---|---|---|---|---|---|---|
| hi | zero_shot | 120 | 0.791 [0.773, 0.808] | - | -0.006 [-0.027, +0.010] | *-0.015 [-0.029, -0.000] worse* |
| hi | final_submitted | 120 | 0.804 [0.786, 0.820] | **+0.013 [+0.001, +0.026] better** | +0.006 [-0.009, +0.020] | -0.002 [-0.009, +0.005] |
| hi | voice_gain_baseline_submitted | 120 | 0.806 [0.783, 0.825] | **+0.015 [+0.000, +0.029] better** | +0.009 [-0.010, +0.025] | - |
| hi | final_previous | 120 | 0.798 [0.784, 0.811] | +0.006 [-0.010, +0.027] | - | -0.009 [-0.025, +0.009] |
| ta | zero_shot | 120 | 0.818 [0.773, 0.856] | - | -0.015 [-0.068, +0.038] | *-0.050 [-0.094, -0.007] worse* |
| ta | final_submitted | 120 | 0.869 [0.836, 0.895] | **+0.051 [+0.005, +0.102] better** | +0.036 [-0.004, +0.079] | +0.002 [-0.021, +0.029] |
| ta | voice_gain_baseline_submitted | 120 | 0.867 [0.834, 0.896] | **+0.050 [+0.007, +0.094] better** | +0.035 [-0.004, +0.077] | - |
| ta | final_previous | 120 | 0.833 [0.789, 0.870] | +0.015 [-0.039, +0.068] | - | -0.035 [-0.078, +0.003] |

## Pronunciation Tamil option C (MMS-1b-all letters) [0, 1]

| lang | system | n | mean [95 % CI] | vs zero_shot (paired diff [CI]) | vs final_previous (paired diff [CI]) | vs voice_gain_baseline_submitted (paired diff [CI]) |
|---|---|---|---|---|---|---|
| ta | zero_shot | 120 | 0.752 [0.733, 0.769] | - | **+0.043 [+0.003, +0.083] better** | -0.008 [-0.023, +0.006] |
| ta | final_submitted | 120 | 0.770 [0.753, 0.786] | **+0.019 [+0.004, +0.035] better** | **+0.062 [+0.023, +0.103] better** | **+0.011 [+0.002, +0.022] better** |
| ta | voice_gain_baseline_submitted | 120 | 0.759 [0.743, 0.777] | +0.008 [-0.006, +0.023] | **+0.051 [+0.014, +0.089] better** | - |
| ta | final_previous | 120 | 0.708 [0.665, 0.745] | *-0.043 [-0.085, -0.003] worse* | - | *-0.051 [-0.090, -0.015] worse* |

## Baseline naturalness UTMOS22 strong (predicted MOS 1-5, not human MOS)

| lang | system | n | mean [95 % CI] | vs zero_shot (paired diff [CI]) | vs final_previous (paired diff [CI]) | vs voice_gain_baseline_submitted (paired diff [CI]) |
|---|---|---|---|---|---|---|
| hi | zero_shot | 120 | 2.797 [2.710, 2.886] | - | *-0.176 [-0.252, -0.106] worse* | *-0.201 [-0.281, -0.123] worse* |
| hi | final_submitted | 120 | 2.991 [2.904, 3.079] | **+0.194 [+0.123, +0.269] better** | +0.018 [-0.034, +0.073] | -0.006 [-0.075, +0.059] |
| hi | voice_gain_baseline_submitted | 120 | 2.998 [2.904, 3.092] | **+0.201 [+0.122, +0.281] better** | +0.025 [-0.037, +0.088] | - |
| hi | final_previous | 120 | 2.973 [2.882, 3.064] | **+0.176 [+0.106, +0.251] better** | - | -0.025 [-0.088, +0.036] |
| ta | zero_shot | 120 | 2.539 [2.466, 2.612] | - | *-0.143 [-0.213, -0.072] worse* | *-0.189 [-0.249, -0.127] worse* |
| ta | final_submitted | 120 | 2.761 [2.684, 2.837] | **+0.222 [+0.158, +0.285] better** | **+0.079 [+0.022, +0.144] better** | +0.033 [-0.014, +0.084] |
| ta | voice_gain_baseline_submitted | 120 | 2.728 [2.649, 2.803] | **+0.189 [+0.125, +0.248] better** | +0.046 [-0.004, +0.095] | - |
| ta | final_previous | 120 | 2.682 [2.601, 2.763] | **+0.143 [+0.071, +0.212] better** | - | -0.046 [-0.096, +0.004] |

## Baseline speaker similarity WavLM-base-plus-SV cosine

| lang | system | n | mean [95 % CI] | vs zero_shot (paired diff [CI]) | vs final_previous (paired diff [CI]) | vs voice_gain_baseline_submitted (paired diff [CI]) |
|---|---|---|---|---|---|---|
| hi | zero_shot | 120 | 0.958 [0.954, 0.962] | - | **+0.008 [+0.004, +0.012] better** | **+0.006 [+0.002, +0.010] better** |
| hi | final_submitted | 120 | 0.950 [0.944, 0.954] | *-0.009 [-0.014, -0.004] worse* | -0.001 [-0.005, +0.003] | -0.003 [-0.006, +0.001] |
| hi | voice_gain_baseline_submitted | 120 | 0.952 [0.948, 0.957] | *-0.006 [-0.010, -0.002] worse* | +0.002 [-0.002, +0.006] | - |
| hi | final_previous | 120 | 0.951 [0.946, 0.955] | *-0.008 [-0.012, -0.004] worse* | - | -0.002 [-0.006, +0.002] |
| ta | zero_shot | 120 | 0.956 [0.952, 0.960] | - | **+0.011 [+0.005, +0.016] better** | **+0.009 [+0.004, +0.013] better** |
| ta | final_submitted | 120 | 0.946 [0.941, 0.951] | *-0.010 [-0.014, -0.006] worse* | +0.001 [-0.004, +0.006] | -0.001 [-0.005, +0.003] |
| ta | voice_gain_baseline_submitted | 120 | 0.947 [0.942, 0.953] | *-0.009 [-0.014, -0.004] worse* | +0.002 [-0.002, +0.007] | - |
| ta | final_previous | 120 | 0.945 [0.939, 0.951] | *-0.011 [-0.016, -0.006] worse* | - | -0.002 [-0.007, +0.002] |

## Baseline pronunciation IndicConformer CTC GOP (mean) [0, 1]

| lang | system | n | mean [95 % CI] | vs zero_shot (paired diff [CI]) | vs final_previous (paired diff [CI]) | vs voice_gain_baseline_submitted (paired diff [CI]) |
|---|---|---|---|---|---|---|
| hi | zero_shot | 120 | 0.957 [0.943, 0.967] | - | *-0.013 [-0.028, -0.004] worse* | -0.008 [-0.022, +0.005] |
| hi | final_submitted | 120 | 0.965 [0.953, 0.973] | +0.009 [-0.004, +0.023] | -0.005 [-0.015, +0.001] | +0.001 [-0.001, +0.003] |
| hi | voice_gain_baseline_submitted | 120 | 0.965 [0.954, 0.972] | +0.008 [-0.005, +0.022] | -0.005 [-0.017, +0.001] | - |
| hi | final_previous | 120 | 0.970 [0.966, 0.974] | **+0.013 [+0.004, +0.028] better** | - | +0.005 [-0.001, +0.017] |
| ta | zero_shot | 120 | 0.982 [0.978, 0.987] | - | **+0.026 [+0.007, +0.048] better** | *-0.005 [-0.007, -0.003] worse* |
| ta | final_submitted | 120 | 0.987 [0.983, 0.990] | **+0.004 [+0.002, +0.006] better** | **+0.030 [+0.011, +0.052] better** | -0.001 [-0.002, +0.000] |
| ta | voice_gain_baseline_submitted | 120 | 0.987 [0.984, 0.990] | **+0.005 [+0.003, +0.007] better** | **+0.031 [+0.012, +0.053] better** | - |
| ta | final_previous | 120 | 0.956 [0.936, 0.974] | *-0.026 [-0.048, -0.007] worse* | - | *-0.031 [-0.053, -0.012] worse* |

## Delivery: articulation rate (syllables/s of speech)

| lang | system | n | mean [95 % CI] | vs zero_shot (paired diff [CI]) | vs final_previous (paired diff [CI]) | vs voice_gain_baseline_submitted (paired diff [CI]) |
|---|---|---|---|---|---|---|
| hi | zero_shot | 120 | 6.664 [6.337, 6.982] | - | +0.898 [+0.685, +1.134] (CI excludes 0) | +0.616 [+0.434, +0.815] (CI excludes 0) |
| hi | final_submitted | 120 | 6.011 [5.731, 6.303] | -0.653 [-0.841, -0.475] (CI excludes 0) | +0.245 [+0.064, +0.426] (CI excludes 0) | -0.037 [-0.116, +0.037] |
| hi | voice_gain_baseline_submitted | 120 | 6.048 [5.777, 6.317] | -0.616 [-0.815, -0.436] (CI excludes 0) | +0.282 [+0.103, +0.470] (CI excludes 0) | - |
| hi | final_previous | 120 | 5.766 [5.599, 5.931] | -0.898 [-1.134, -0.686] (CI excludes 0) | - | -0.282 [-0.472, -0.105] (CI excludes 0) |
| ta | zero_shot | 120 | 5.506 [5.249, 5.777] | - | -0.838 [-1.449, -0.273] (CI excludes 0) | -0.173 [-0.384, +0.019] |
| ta | final_submitted | 120 | 5.744 [5.518, 5.974] | +0.239 [+0.017, +0.469] (CI excludes 0) | -0.599 [-1.125, -0.114] (CI excludes 0) | +0.065 [-0.026, +0.163] |
| ta | voice_gain_baseline_submitted | 120 | 5.679 [5.480, 5.900] | +0.173 [-0.019, +0.379] | -0.665 [-1.206, -0.175] (CI excludes 0) | - |
| ta | final_previous | 120 | 6.344 [5.825, 6.952] | +0.838 [+0.272, +1.440] (CI excludes 0) | - | +0.665 [+0.167, +1.203] (CI excludes 0) |

## Delivery: share with pace label 'normal' (native read-speech p10-p90)

| lang | system | n | mean [95 % CI] | vs zero_shot (paired diff [CI]) | vs final_previous (paired diff [CI]) | vs voice_gain_baseline_submitted (paired diff [CI]) |
|---|---|---|---|---|---|---|
| hi | zero_shot | 120 | 0.617 [0.533, 0.700] | - | *-0.175 [-0.292, -0.067] worse* | -0.033 [-0.133, +0.058] |
| hi | final_submitted | 120 | 0.633 [0.550, 0.717] | +0.017 [-0.083, +0.117] | *-0.158 [-0.233, -0.083] worse* | -0.017 [-0.067, +0.033] |
| hi | voice_gain_baseline_submitted | 120 | 0.650 [0.558, 0.725] | +0.033 [-0.058, +0.133] | *-0.142 [-0.225, -0.067] worse* | - |
| hi | final_previous | 120 | 0.792 [0.708, 0.858] | **+0.175 [+0.067, +0.292] better** | - | **+0.142 [+0.067, +0.225] better** |
| ta | zero_shot | 120 | 0.558 [0.475, 0.642] | - | *-0.150 [-0.267, -0.042] worse* | *-0.158 [-0.258, -0.067] worse* |
| ta | final_submitted | 120 | 0.742 [0.658, 0.817] | **+0.183 [+0.092, +0.283] better** | +0.033 [-0.050, +0.117] | +0.025 [-0.033, +0.092] |
| ta | voice_gain_baseline_submitted | 120 | 0.717 [0.633, 0.792] | **+0.158 [+0.067, +0.258] better** | +0.008 [-0.083, +0.100] | - |
| ta | final_previous | 120 | 0.708 [0.625, 0.783] | **+0.150 [+0.042, +0.267] better** | - | -0.008 [-0.100, +0.083] |

## Delivery: final pitch rise (semitones)

| lang | system | n | mean [95 % CI] | vs zero_shot (paired diff [CI]) | vs final_previous (paired diff [CI]) | vs voice_gain_baseline_submitted (paired diff [CI]) |
|---|---|---|---|---|---|---|
| hi | zero_shot | 120 | 1.791 [0.968, 2.744] | - | -0.081 [-1.304, +1.130] | -0.396 [-1.862, +1.025] |
| hi | final_submitted | 120 | 1.849 [1.054, 2.724] | +0.058 [-0.976, +1.053] | -0.026 [-1.081, +0.942] | -0.338 [-1.660, +0.970] |
| hi | voice_gain_baseline_submitted | 120 | 2.187 [0.892, 3.601] | +0.396 [-1.031, +1.825] | +0.188 [-1.219, +1.625] | - |
| hi | final_previous | 119 | 1.888 [1.164, 2.683] | +0.081 [-1.148, +1.292] | - | -0.188 [-1.635, +1.163] |
| ta | zero_shot | 119 | 1.492 [0.670, 2.428] | - | -0.453 [-1.524, +0.433] | +0.904 [-0.069, +1.975] |
| ta | final_submitted | 120 | 1.437 [0.767, 2.170] | -0.035 [-0.878, +0.757] | -0.598 [-1.678, +0.378] | +0.844 [+0.050, +1.730] (CI excludes 0) |
| ta | voice_gain_baseline_submitted | 120 | 0.593 [0.181, 0.961] | -0.904 [-1.977, +0.063] | -1.442 [-2.661, -0.403] (CI excludes 0) | - |
| ta | final_previous | 120 | 2.036 [1.053, 3.215] | +0.453 [-0.435, +1.521] | - | +1.442 [+0.399, +2.655] (CI excludes 0) |

## Delivery: share whose ending matches the text (question / statement)

| lang | system | n | mean [95 % CI] | vs zero_shot (paired diff [CI]) | vs final_previous (paired diff [CI]) | vs voice_gain_baseline_submitted (paired diff [CI]) |
|---|---|---|---|---|---|---|
| hi | zero_shot | 120 | 0.600 [0.517, 0.692] | - | **+0.151 [+0.025, +0.261] better** | +0.058 [-0.050, +0.158] |
| hi | final_submitted | 120 | 0.517 [0.425, 0.608] | -0.083 [-0.200, +0.033] | +0.067 [-0.042, +0.168] | -0.025 [-0.125, +0.067] |
| hi | voice_gain_baseline_submitted | 120 | 0.542 [0.442, 0.625] | -0.058 [-0.158, +0.050] | +0.101 [-0.008, +0.210] | - |
| hi | final_previous | 119 | 0.445 [0.361, 0.538] | *-0.151 [-0.269, -0.025] worse* | - | -0.101 [-0.210, +0.008] |
| ta | zero_shot | 119 | 0.613 [0.529, 0.697] | - | -0.059 [-0.168, +0.059] | -0.017 [-0.134, +0.092] |
| ta | final_submitted | 120 | 0.575 [0.483, 0.667] | -0.042 [-0.151, +0.050] | -0.092 [-0.192, +0.008] | -0.050 [-0.150, +0.058] |
| ta | voice_gain_baseline_submitted | 120 | 0.625 [0.542, 0.717] | +0.017 [-0.092, +0.134] | -0.042 [-0.150, +0.067] | - |
| ta | final_previous | 120 | 0.667 [0.575, 0.742] | +0.059 [-0.059, +0.168] | - | +0.042 [-0.075, +0.150] |

## Conversational: P(conversational) (calibrated; not a human rating)

| lang | system | n | mean [95 % CI] | vs zero_shot (paired diff [CI]) | vs final_previous (paired diff [CI]) | vs voice_gain_baseline_submitted (paired diff [CI]) |
|---|---|---|---|---|---|---|
| hi | zero_shot | 120 | 0.709 [0.654, 0.762] | - | +0.193 [+0.145, +0.238] (CI excludes 0) | +0.174 [+0.117, +0.224] (CI excludes 0) |
| hi | final_submitted | 120 | 0.545 [0.489, 0.602] | -0.164 [-0.211, -0.114] (CI excludes 0) | +0.029 [-0.013, +0.071] | +0.010 [-0.034, +0.049] |
| hi | voice_gain_baseline_submitted | 120 | 0.535 [0.474, 0.593] | -0.174 [-0.224, -0.117] (CI excludes 0) | +0.019 [-0.025, +0.065] | - |
| hi | final_previous | 120 | 0.516 [0.466, 0.565] | -0.193 [-0.238, -0.145] (CI excludes 0) | - | -0.019 [-0.065, +0.025] |
| ta | zero_shot | 120 | 0.536 [0.472, 0.604] | - | +0.127 [+0.051, +0.195] (CI excludes 0) | +0.124 [+0.059, +0.187] (CI excludes 0) |
| ta | final_submitted | 120 | 0.440 [0.384, 0.500] | -0.096 [-0.167, -0.023] (CI excludes 0) | +0.016 [-0.038, +0.078] | +0.028 [-0.034, +0.085] |
| ta | voice_gain_baseline_submitted | 120 | 0.413 [0.349, 0.472] | -0.124 [-0.188, -0.060] (CI excludes 0) | -0.009 [-0.066, +0.044] | - |
| ta | final_previous | 112 | 0.416 [0.352, 0.479] | -0.127 [-0.195, -0.052] (CI excludes 0) | - | +0.009 [-0.045, +0.065] |

## Conversational: words-blind delivery P(conversational)

| lang | system | n | mean [95 % CI] | vs zero_shot (paired diff [CI]) | vs final_previous (paired diff [CI]) | vs voice_gain_baseline_submitted (paired diff [CI]) |
|---|---|---|---|---|---|---|
| hi | zero_shot | 120 | 0.532 [0.486, 0.574] | - | +0.089 [+0.045, +0.129] (CI excludes 0) | +0.069 [+0.024, +0.115] (CI excludes 0) |
| hi | final_submitted | 120 | 0.457 [0.413, 0.502] | -0.075 [-0.111, -0.034] (CI excludes 0) | +0.015 [-0.017, +0.046] | -0.006 [-0.036, +0.023] |
| hi | voice_gain_baseline_submitted | 120 | 0.463 [0.414, 0.507] | -0.069 [-0.115, -0.024] (CI excludes 0) | +0.021 [-0.015, +0.054] | - |
| hi | final_previous | 120 | 0.442 [0.400, 0.483] | -0.089 [-0.130, -0.045] (CI excludes 0) | - | -0.021 [-0.055, +0.014] |
| ta | zero_shot | 120 | 0.457 [0.402, 0.510] | - | -0.031 [-0.084, +0.021] | -0.005 [-0.059, +0.048] |
| ta | final_submitted | 120 | 0.494 [0.447, 0.543] | +0.037 [-0.015, +0.088] | +0.001 [-0.049, +0.044] | +0.032 [-0.008, +0.069] |
| ta | voice_gain_baseline_submitted | 120 | 0.462 [0.415, 0.516] | +0.005 [-0.048, +0.059] | -0.027 [-0.074, +0.018] | - |
| ta | final_previous | 112 | 0.488 [0.427, 0.544] | +0.031 [-0.022, +0.083] | - | +0.027 [-0.018, +0.074] |

