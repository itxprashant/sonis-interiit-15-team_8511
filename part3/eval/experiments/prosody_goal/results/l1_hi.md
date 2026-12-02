# L1: L against F, paired over replies (seeds averaged), 95% bootstrap over replies, 10,000 resamples

Facts heard (Indic-Transcribe): lower bound >= 0. Facts heard (Whisper, second recogniser): lower bound >= -0.02. Gain: codes exact lower bound > 0, or unplanned pauses per reply upper bound < 0.

| voice | criterion | L - F | holds |
|---|---|---|---|
| member_k_pvcmix_hi | facts | -0.150 [-0.257, -0.069] (n=24) | no |
| member_k_pvcmix_hi | second | -0.098 [-0.186, -0.021] (n=24) | no |
| member_k_pvcmix_hi | codes | -0.333 [-0.667, -0.056] (n=6) | no |
| member_k_pvcmix_hi | unplanned | -0.011 [-0.033, +0.000] (n=30) | no |
| member_k_pvcmix_hi | gain | none | no |
| v3_bn_male_bn_hi | facts | -0.038 [-0.106, +0.008] (n=24) | no |
| v3_bn_male_bn_hi | second | -0.076 [-0.164, -0.005] (n=24) | no |
| v3_bn_male_bn_hi | codes | -0.333 [-0.667, -0.056] (n=6) | no |
| v3_bn_male_bn_hi | unplanned | -0.533 [-0.711, -0.367] (n=30) | yes |
| v3_bn_male_bn_hi | gain | unplanned pauses | yes |
| v3_gu_female_en_hi | facts | -0.039 [-0.075, -0.012] (n=24) | no |
| v3_gu_female_en_hi | second | -0.067 [-0.146, +0.014] (n=24) | no |
| v3_gu_female_en_hi | codes | -0.111 [-0.222, +0.000] (n=6) | no |
| v3_gu_female_en_hi | unplanned | -2.844 [-3.333, -2.367] (n=30) | yes |
| v3_gu_female_en_hi | gain | unplanned pauses | yes |
| v3_gu_male_en_hi | facts | -0.054 [-0.124, -0.004] (n=24) | no |
| v3_gu_male_en_hi | second | -0.081 [-0.148, -0.016] (n=24) | no |
| v3_gu_male_en_hi | codes | -0.222 [-0.444, -0.056] (n=6) | no |
| v3_gu_male_en_hi | unplanned | -0.644 [-0.978, -0.322] (n=30) | yes |
| v3_gu_male_en_hi | gain | unplanned pauses | yes |

| voice | arm | facts | facts (Whisper) | codes exact | unplanned / reply | frames / reply | generation s |
|---|---|---|---|---|---|---|---|
| member_k_pvcmix_hi | A | 0.867 | 0.809 | 0.833 | 0.078 | 233 | 1.15 |
| member_k_pvcmix_hi | F | 0.995 | 0.920 | 0.944 | 0.011 | 276 | 4.25 |
| member_k_pvcmix_hi | L | 0.845 | 0.822 | 0.611 | 0.000 | 221 | 4.26 |
| v3_bn_male_bn_hi | A | 0.988 | 0.809 | 1.000 | 0.533 | 321 | 1.43 |
| v3_bn_male_bn_hi | F | 0.988 | 0.862 | 0.944 | 0.700 | 331 | 4.75 |
| v3_bn_male_bn_hi | L | 0.950 | 0.786 | 0.611 | 0.167 | 271 | 4.70 |
| v3_gu_female_en_hi | A | 0.976 | 0.870 | 0.889 | 4.000 | 426 | 1.43 |
| v3_gu_female_en_hi | F | 1.000 | 0.918 | 1.000 | 3.689 | 429 | 4.29 |
| v3_gu_female_en_hi | L | 0.961 | 0.851 | 0.889 | 0.844 | 321 | 4.25 |
| v3_gu_male_en_hi | A | 0.964 | 0.811 | 0.833 | 1.444 | 427 | 1.56 |
| v3_gu_male_en_hi | F | 0.988 | 0.881 | 0.944 | 1.111 | 431 | 4.64 |
| v3_gu_male_en_hi | L | 0.934 | 0.800 | 0.722 | 0.467 | 358 | 4.56 |

Total frames, L - F (reported, not gated) and cost:

| voice | frames | generation s | first audio s | facts, L - A |
|---|---|---|---|---|
| member_k_pvcmix_hi | -55.233 [-63.500, -47.899] (n=30) | +0.018 [+0.006, +0.029] (n=30) | +0.008 [+0.003, +0.014] (n=30) | -0.022 [-0.152, +0.087] (n=24) |
| v3_bn_male_bn_hi | -59.967 [-70.601, -49.667] (n=30) | -0.048 [-0.064, -0.034] (n=30) | -0.003 [-0.008, +0.004] (n=30) | -0.038 [-0.108, +0.012] (n=24) |
| v3_gu_female_en_hi | -108.067 [-125.867, -91.700] (n=30) | -0.038 [-0.060, -0.016] (n=30) | -0.029 [-0.043, -0.014] (n=30) | -0.015 [-0.060, +0.027] (n=24) |
| v3_gu_male_en_hi | -72.433 [-85.700, -59.499] (n=30) | -0.077 [-0.098, -0.058] (n=30) | -0.008 [-0.016, +0.001] (n=30) | -0.030 [-0.105, +0.034] (n=24) |

L1 hi voice member_k_pvcmix_hi: FAIL
L1 hi voice v3_bn_male_bn_hi: FAIL
L1 hi voice v3_gu_female_en_hi: FAIL
L1 hi voice v3_gu_male_en_hi: FAIL
L1 hi: FAIL (Part 2 speaker passes and >= 2 of 3 held-out slow voices pass). Gates run: 4 criteria over 4 voices, no multiplicity correction.

