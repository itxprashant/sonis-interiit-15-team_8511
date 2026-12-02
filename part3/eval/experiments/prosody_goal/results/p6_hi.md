# P6: PP against R, paired over replies (seeds averaged), 95% bootstrap over replies, 10,000 resamples

Margins: facts lower bound >= -0.05, unplanned pauses upper bound <= +0.15, marks with a pause lower bound >= -0.02. n needed = ((1.96 + 1.28) * sd / margin)^2 with this run's SD; underpowered above 120.

| voice | criterion | PP - R | SD | n needed | status |
|---|---|---|---|---|---|
| member_k_pvcmix_hi | facts | +0.007 [-0.001, +0.019] (n=96) | 0.052 | 12 | holds |
| member_k_pvcmix_hi | unplanned | -0.000 [-0.017, +0.017] (n=120) | 0.097 | 5 | holds |
| member_k_pvcmix_hi | marks | -0.053 [-0.080, -0.030] (n=120) | 0.139 | 504 | underpowered: reported, not gated |
| v3_bn_male_bn_hi | facts | -0.001 [-0.013, +0.011] (n=96) | 0.060 | 16 | holds |
| v3_bn_male_bn_hi | unplanned | -0.319 [-0.442, -0.206] (n=120) | 0.673 | 212 | underpowered: reported, not gated |
| v3_bn_male_bn_hi | marks | -0.040 [-0.063, -0.020] (n=120) | 0.121 | 382 | underpowered: reported, not gated |
| v3_gu_female_en_hi | facts | +0.001 [-0.009, +0.012] (n=96) | 0.053 | 12 | holds |
| v3_gu_female_en_hi | unplanned | -1.125 [-1.358, -0.892] (n=120) | 1.315 | 807 | underpowered: reported, not gated |
| v3_gu_female_en_hi | marks | -0.046 [-0.070, -0.025] (n=120) | 0.126 | 415 | underpowered: reported, not gated |
| v3_gu_male_en_hi | facts | -0.014 [-0.031, +0.001] (n=96) | 0.080 | 27 | holds |
| v3_gu_male_en_hi | unplanned | -0.569 [-0.700, -0.447] (n=120) | 0.711 | 236 | underpowered: reported, not gated |
| v3_gu_male_en_hi | marks | -0.034 [-0.056, -0.015] (n=120) | 0.116 | 355 | underpowered: reported, not gated |

| voice | arm | facts share | unplanned / reply | marks with a pause | planned cuts / reply | generation s | first audio s |
|---|---|---|---|---|---|---|---|
| member_k_pvcmix_hi | A | 0.913 | 0.069 | 0.426 | 0.00 | 1.16 | 1.16 |
| member_k_pvcmix_hi | R | 0.985 | 0.019 | 0.999 | 3.48 | 4.23 | 0.94 |
| member_k_pvcmix_hi | PP | 0.993 | 0.019 | 0.946 | 6.37 | 6.95 | 0.94 |
| v3_bn_male_bn_hi | A | 0.997 | 0.578 | 0.926 | 0.00 | 1.43 | 1.43 |
| v3_bn_male_bn_hi | R | 0.992 | 0.858 | 1.000 | 3.48 | 4.76 | 1.13 |
| v3_bn_male_bn_hi | PP | 0.991 | 0.539 | 0.960 | 6.37 | 7.54 | 1.03 |
| v3_gu_female_en_hi | A | 0.988 | 3.964 | 0.983 | 0.00 | 1.52 | 1.52 |
| v3_gu_female_en_hi | R | 0.990 | 3.503 | 1.000 | 3.48 | 4.28 | 0.98 |
| v3_gu_female_en_hi | PP | 0.992 | 2.378 | 0.953 | 6.37 | 6.94 | 0.94 |
| v3_gu_male_en_hi | A | 0.975 | 1.433 | 0.964 | 0.00 | 1.65 | 1.65 |
| v3_gu_male_en_hi | R | 0.991 | 0.978 | 0.997 | 3.48 | 4.63 | 1.10 |
| v3_gu_male_en_hi | PP | 0.977 | 0.408 | 0.964 | 6.37 | 7.21 | 0.99 |

Cost, PP - R (paired over replies; reported, not gated):

| voice | generation s | first audio s |
|---|---|---|
| member_k_pvcmix_hi | +2.719 [+2.398, +3.048] (n=120) | +0.008 [+0.004, +0.012] (n=120) |
| v3_bn_male_bn_hi | +2.783 [+2.455, +3.125] (n=120) | -0.099 [-0.150, -0.069] (n=120) |
| v3_gu_female_en_hi | +2.664 [+2.353, +2.999] (n=120) | -0.032 [-0.042, -0.022] (n=120) |
| v3_gu_male_en_hi | +2.584 [+2.280, +2.905] (n=120) | -0.110 [-0.125, -0.095] (n=120) |

Reference, PP - A (facts share, paired; reported only):
- member_k_pvcmix_hi: +0.080 [+0.052, +0.110] (n=96)
- v3_bn_male_bn_hi: -0.005 [-0.016, +0.003] (n=96)
- v3_gu_female_en_hi: +0.003 [-0.009, +0.016] (n=96)
- v3_gu_male_en_hi: +0.002 [-0.017, +0.020] (n=96)

Pooled over voices (reported, never gated): facts -0.001 [-0.007, +0.004] (n=96); unplanned -0.503 [-0.603, -0.408] (n=120); marks -0.043 [-0.060, -0.027] (n=120)

P6 hi voice member_k_pvcmix_hi: NOT GATED (marks underpowered (n needed 504))
P6 hi voice v3_bn_male_bn_hi: NOT GATED (unplanned underpowered (n needed 212), marks underpowered (n needed 382))
P6 hi voice v3_gu_female_en_hi: NOT GATED (unplanned underpowered (n needed 807), marks underpowered (n needed 415))
P6 hi voice v3_gu_male_en_hi: NOT GATED (unplanned underpowered (n needed 236), marks underpowered (n needed 355))
P6 hi: NOT DECIDED (Part 2 speaker passes and >= 2 of 3 held-out slow voices pass). Tamil: P not admitted (P5 failed), not run. Gates run: 12 criteria over 4 voices, no multiplicity correction.

