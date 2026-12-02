# L2: R2 against R, replies hi_v18, paired over replies (seeds averaged), 95% bootstrap over replies

| voice | criterion | R2 - R | SD | replies for +0.05 (info) | status |
|---|---|---|---|---|---|
| member_k_pvcmix_hi | facts (needs lower bound > 0) | +0.000 [+0.000, +0.000] (n=10) | 0.000 | 0 | FAILS |
| member_k_pvcmix_hi | unplanned (needs upper bound <= +0.15) | -0.800 [-1.117, -0.483] (n=20) | 0.721 | - | holds |
| member_k_pvcmix_hi | marks (reported) | +0.000 [+0.000, +0.000] (n=6) | 0.000 | - | reported |
| v3_bn_male_bn_hi | facts (needs lower bound > 0) | +0.000 [+0.000, +0.000] (n=10) | 0.000 | 0 | FAILS |
| v3_bn_male_bn_hi | unplanned (needs upper bound <= +0.15) | -0.617 [-0.883, -0.350] (n=20) | 0.614 | - | holds |
| v3_bn_male_bn_hi | marks (reported) | +0.000 [+0.000, +0.000] (n=6) | 0.000 | - | reported |
| v3_gu_female_en_hi | facts (needs lower bound > 0) | +0.033 [+0.000, +0.100] (n=10) | 0.105 | 47 | FAILS |
| v3_gu_female_en_hi | unplanned (needs upper bound <= +0.15) | -1.250 [-1.667, -0.817] (n=20) | 1.002 | - | holds |
| v3_gu_female_en_hi | marks (reported) | +0.000 [+0.000, +0.000] (n=6) | 0.000 | - | reported |
| v3_gu_male_en_hi | facts (needs lower bound > 0) | +0.017 [+0.000, +0.050] (n=10) | 0.053 | 12 | FAILS |
| v3_gu_male_en_hi | unplanned (needs upper bound <= +0.15) | -1.400 [-1.783, -1.000] (n=20) | 0.902 | - | holds |
| v3_gu_male_en_hi | marks (reported) | +0.000 [+0.000, +0.000] (n=5) | 0.000 | - | reported |

| voice | arm | facts share | unplanned / reply | marks with a pause | planned cuts / reply | generation s | first audio s |
|---|---|---|---|---|---|---|---|
| member_k_pvcmix_hi | R | 1.000 | 1.167 | 1.000 | 0.30 | 1.39 | 1.11 |
| member_k_pvcmix_hi | R2 | 1.000 | 0.367 | 1.000 | 1.40 | 2.26 | 0.95 |
| v3_bn_male_bn_hi | R | 1.000 | 2.333 | 1.000 | 0.30 | 1.64 | 1.32 |
| v3_bn_male_bn_hi | R2 | 1.000 | 1.717 | 1.000 | 1.40 | 2.68 | 1.15 |
| v3_gu_female_en_hi | R | 0.967 | 6.433 | 1.000 | 0.30 | 1.53 | 1.24 |
| v3_gu_female_en_hi | R2 | 1.000 | 5.183 | 1.000 | 1.40 | 2.40 | 1.03 |
| v3_gu_male_en_hi | R | 0.983 | 4.300 | 1.000 | 0.30 | 1.71 | 1.40 |
| v3_gu_male_en_hi | R2 | 1.000 | 2.900 | 1.000 | 1.40 | 2.84 | 1.15 |

Replies left out because R2 and R are one clip: member_k_pvcmix_hi 0; v3_bn_male_bn_hi 0; v3_gu_female_en_hi 0; v3_gu_male_en_hi 0
Cost, R2 - R (reported): member_k_pvcmix_hi generation +0.873 [+0.772, +1.015] (n=20); v3_bn_male_bn_hi generation +1.040 [+0.931, +1.193] (n=20); v3_gu_female_en_hi generation +0.872 [+0.780, +0.999] (n=20); v3_gu_male_en_hi generation +1.131 [+0.881, +1.495] (n=20)

L2 hi voice member_k_pvcmix_hi: FAIL
L2 hi voice v3_bn_male_bn_hi: FAIL
L2 hi voice v3_gu_female_en_hi: FAIL
L2 hi voice v3_gu_male_en_hi: FAIL
L2 hi: FAIL (dropped) (Part 2 speaker passes and >= 2 of 3 held-out slow voices pass). Tamil: not run (P5 failed). Gates run: 8 criteria over 4 voices, no multiplicity correction.

