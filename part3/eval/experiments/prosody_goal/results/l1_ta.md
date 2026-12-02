# L1: L against F, paired over replies (seeds averaged), 95% bootstrap over replies, 10,000 resamples

Facts heard (Indic-Transcribe): lower bound >= 0. Facts heard (Whisper, second recogniser): lower bound >= -0.02. Gain: codes exact lower bound > 0, or unplanned pauses per reply upper bound < 0.

| voice | criterion | L - F | holds |
|---|---|---|---|
| member_k_pvcmix_ta | facts | -0.013 [-0.062, +0.028] (n=24) | no |
| member_k_pvcmix_ta | second | -0.000 [-0.061, +0.062] (n=24) | no |
| member_k_pvcmix_ta | codes | +0.056 [+0.000, +0.167] (n=6) | no |
| member_k_pvcmix_ta | unplanned | -0.011 [-0.122, +0.100] (n=30) | no |
| member_k_pvcmix_ta | gain | none | no |
| v3_bn_male_bn_ta | facts | -0.018 [-0.056, +0.012] (n=24) | no |
| v3_bn_male_bn_ta | second | -0.066 [-0.138, -0.007] (n=24) | no |
| v3_bn_male_bn_ta | codes | +0.000 [-0.167, +0.167] (n=6) | no |
| v3_bn_male_bn_ta | unplanned | -2.011 [-2.489, -1.511] (n=30) | yes |
| v3_bn_male_bn_ta | gain | unplanned pauses | yes |
| v3_gu_female_en_ta | facts | -0.017 [-0.056, +0.014] (n=24) | no |
| v3_gu_female_en_ta | second | +0.060 [-0.021, +0.146] (n=24) | no |
| v3_gu_female_en_ta | codes | +0.000 [-0.167, +0.167] (n=6) | no |
| v3_gu_female_en_ta | unplanned | -6.356 [-7.722, -5.078] (n=30) | yes |
| v3_gu_female_en_ta | gain | unplanned pauses | yes |
| v3_gu_male_en_ta | facts | -0.017 [-0.067, +0.028] (n=24) | no |
| v3_gu_male_en_ta | second | +0.108 [+0.009, +0.229] (n=24) | yes |
| v3_gu_male_en_ta | codes | -0.056 [-0.167, +0.000] (n=6) | no |
| v3_gu_male_en_ta | unplanned | -1.122 [-1.522, -0.733] (n=30) | yes |
| v3_gu_male_en_ta | gain | unplanned pauses | yes |

| voice | arm | facts | facts (Whisper) | codes exact | unplanned / reply | frames / reply | generation s |
|---|---|---|---|---|---|---|---|
| member_k_pvcmix_ta | A | 0.821 | 0.723 | 0.556 | 0.511 | 278 | 1.37 |
| member_k_pvcmix_ta | F | 0.963 | 0.803 | 0.889 | 0.189 | 289 | 4.15 |
| member_k_pvcmix_ta | L | 0.950 | 0.803 | 0.944 | 0.178 | 272 | 4.14 |
| v3_bn_male_bn_ta | A | 0.986 | 0.912 | 0.889 | 2.811 | 374 | 1.72 |
| v3_bn_male_bn_ta | F | 0.976 | 0.890 | 0.889 | 3.344 | 379 | 5.14 |
| v3_bn_male_bn_ta | L | 0.957 | 0.824 | 0.889 | 1.333 | 317 | 5.04 |
| v3_gu_female_en_ta | A | 0.979 | 0.763 | 0.833 | 10.789 | 551 | 1.93 |
| v3_gu_female_en_ta | F | 0.993 | 0.848 | 0.944 | 10.456 | 550 | 4.01 |
| v3_gu_female_en_ta | L | 0.976 | 0.909 | 0.944 | 4.100 | 419 | 3.89 |
| v3_gu_male_en_ta | A | 0.882 | 0.676 | 0.556 | 3.911 | 498 | 2.25 |
| v3_gu_male_en_ta | F | 0.978 | 0.791 | 0.944 | 2.867 | 498 | 5.11 |
| v3_gu_male_en_ta | L | 0.961 | 0.898 | 0.889 | 1.744 | 405 | 4.98 |

Total frames, L - F (reported, not gated) and cost:

| voice | frames | generation s | first audio s | facts, L - A |
|---|---|---|---|---|
| member_k_pvcmix_ta | -17.200 [-23.533, -10.900] (n=30) | -0.012 [-0.035, +0.010] (n=30) | +0.000 [-0.008, +0.007] (n=30) | +0.130 [+0.076, +0.186] (n=24) |
| v3_bn_male_bn_ta | -61.767 [-72.333, -51.767] (n=30) | -0.100 [-0.130, -0.069] (n=30) | -0.033 [-0.048, -0.019] (n=30) | -0.029 [-0.100, +0.020] (n=24) |
| v3_gu_female_en_ta | -130.500 [-153.067, -109.400] (n=30) | -0.119 [-0.161, -0.083] (n=30) | -0.050 [-0.069, -0.030] (n=30) | -0.004 [-0.045, +0.035] (n=24) |
| v3_gu_male_en_ta | -92.633 [-108.133, -78.633] (n=30) | -0.130 [-0.171, -0.092] (n=30) | -0.037 [-0.054, -0.020] (n=30) | +0.079 [+0.013, +0.154] (n=24) |

L1 ta voice member_k_pvcmix_ta: FAIL
L1 ta voice v3_bn_male_bn_ta: FAIL
L1 ta voice v3_gu_female_en_ta: FAIL
L1 ta voice v3_gu_male_en_ta: FAIL
L1 ta: FAIL (Part 2 speaker passes and >= 2 of 3 held-out slow voices pass). Gates run: 4 criteria over 4 voices, no multiplicity correction.

