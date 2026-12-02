# Layer-disentangled guidance and the plan's structure in one call: the eighth stage's pilot

Development replies, three seeds. Codes read with names written together counted.

**ta, v3_bn_male_bn_ta, the tightened prompt with the push towards the text (run prosody_ta_served_replicate_01, 199472.cluster)**

| arm | L first audio, 15–25 s | M1 facts, 15–25 s, against HtW331 | P1 facts and codes, against A | P2 unmarked pauses per reply, arm − A | P3 places inside a fact with a pause | P4 speaker similarity to the served prompt | S4 marks with a pause, arm − A | S5 every phrase spoken | all hold |
|---|---|---|---|---|---|---|---|---|---|
| HtW331 | – | – | facts 77 against 77 of 81; codes 15 against 16 of 18: holds | -0.561 [-1.061, -0.061]: holds | 9/143 against 24/144: holds | 0.863, arm − A +0.011 [+0.006, +0.015], 0 under 0.5: holds | +0.025 [+0.000, +0.053]: holds | – | yes |
| StW331pk | 1.14 s; − HtW331 -3.251 [-3.292, -3.214]: holds | 81 against 74 of 81: holds | facts 76 against 77 of 81; codes 15 against 16 of 18: holds | -0.424 [-0.939, +0.076]: **fails** | 17/140 against 24/144: holds | 0.868, arm − A +0.016 [+0.012, +0.021], 0 under 0.5: holds | +0.020 [-0.005, +0.048]: holds | a phrase left silent in 0 of 90 clips: holds | no |
| StW331pkc | 1.14 s; − HtW331 -3.251 [-3.292, -3.212]: holds | 81 against 74 of 81: holds | facts 79 against 77 of 81; codes 18 against 16 of 18: holds | -0.455 [-0.970, +0.045]: **fails** | 14/136 against 24/144: holds | 0.868, arm − A +0.015 [+0.010, +0.020], 0 under 0.5: holds | +0.025 [+0.005, +0.051]: holds | a phrase left silent in 0 of 18 clips: holds | no |

*The arm this round judges is StW331pkc (the round's choice file, written before its audio); the others are references.*

**v3_bn_male_bn_ta, the third line: nothing carried.**

| arm | facts | 15–25 s | codes | marks with a pause | unmarked pauses per reply | places inside a fact with a pause | unmarked pauses per 15–25 s message | seconds | seconds to generate | generation, 15–25 s (s) | similarity to the served prompt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 77/81 | 78/81 | 16/18 | 148/153 = 0.97 | 2.48 | 24/144 | 4.75 | 12.0 | 1.60 | 2.43 | 0.852 |
| HtW331 | 77/81 | 74/81 | 15/18 | 150/151 = 0.99 | 1.92 | 9/143 | 3.42 | 12.2 | 2.83 | 4.39 | 0.863 |
| StW331pk | 76/81 | 81/81 | 15/18 | 151/153 = 0.99 | 2.06 | 17/140 | 2.96 | 11.7 | 3.97 | 7.34 | 0.868 |
| StW331pkc | 79/81 | 81/81 | 18/18 | 153/154 = 0.99 | 2.03 | 14/136 | 3.17 | 11.7 | 3.97 | 7.35 | 0.868 |

**ta, v3_gu_female_en_ta, the tightened prompt with the push towards the text (run prosody_ta_served_replicate_01, 199472.cluster)**

| arm | L first audio, 15–25 s | M1 facts, 15–25 s, against HtW331 | P1 facts and codes, against A | P2 unmarked pauses per reply, arm − A | P3 places inside a fact with a pause | P4 speaker similarity to the served prompt | S4 marks with a pause, arm − A | S5 every phrase spoken | all hold |
|---|---|---|---|---|---|---|---|---|---|
| HtW331 | – | – | facts 79 against 80 of 81; codes 15 against 18 of 18: **fails** | -5.576 [-6.303, -4.803]: holds | 35/189 against 117/176: holds | 0.856, arm − A -0.019 [-0.027, -0.012], 0 under 0.5: holds | +0.010 [-0.023, +0.043]: holds | – | no |
| StW331pk | 0.99 s; − HtW331 -3.094 [-3.161, -3.019]: holds | 81 against 78 of 81: holds | facts 81 against 80 of 81; codes 15 against 18 of 18: **fails** | -6.348 [-6.985, -5.712]: holds | 27/179 against 117/176: holds | 0.864, arm − A -0.011 [-0.015, -0.007], 0 under 0.5: holds | +0.008 [-0.040, +0.045]: holds | a phrase left silent in 0 of 90 clips: holds | no |
| StW331pkc | 0.99 s; − HtW331 -3.095 [-3.163, -3.018]: holds | 81 against 78 of 81: holds | facts 80 against 80 of 81; codes 14 against 18 of 18: **fails** | -6.348 [-7.045, -5.697]: holds | 27/174 against 117/176: holds | 0.865, arm − A -0.010 [-0.014, -0.006], 0 under 0.5: holds | +0.008 [-0.040, +0.045]: holds | a phrase left silent in 0 of 18 clips: holds | no |

*The arm this round judges is StW331pkc (the round's choice file, written before its audio); the others are references.*

**v3_gu_female_en_ta, the third line: nothing carried.**

| arm | facts | 15–25 s | codes | marks with a pause | unmarked pauses per reply | places inside a fact with a pause | unmarked pauses per 15–25 s message | seconds | seconds to generate | generation, 15–25 s (s) | similarity to the served prompt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 80/81 | 81/81 | 18/18 | 154/158 = 0.97 | 9.42 | 117/176 | 20.33 | 18.1 | 1.43 | 4.33 | 0.875 |
| HtW331 | 79/81 | 78/81 | 15/18 | 153/156 = 0.98 | 3.85 | 35/189 | 7.75 | 15.9 | 2.28 | 4.08 | 0.856 |
| StW331pk | 81/81 | 81/81 | 15/18 | 150/153 = 0.98 | 3.08 | 27/179 | 6.88 | 15.1 | 3.24 | 6.17 | 0.864 |
| StW331pkc | 80/81 | 81/81 | 14/18 | 151/154 = 0.98 | 3.08 | 27/174 | 7.33 | 15.2 | 3.25 | 6.18 | 0.865 |

**ta, v3_gu_male_en_ta, the tightened prompt with the push towards the text (run prosody_ta_served_replicate_01, 199472.cluster)**

| arm | L first audio, 15–25 s | M1 facts, 15–25 s, against HtW331 | P1 facts and codes, against A | P2 unmarked pauses per reply, arm − A | P3 places inside a fact with a pause | P4 speaker similarity to the served prompt | S4 marks with a pause, arm − A | S5 every phrase spoken | all hold |
|---|---|---|---|---|---|---|---|---|---|
| HtW331 | – | – | facts 80 against 74 of 81; codes 14 against 17 of 18: **fails** | -1.212 [-1.697, -0.727]: holds | 12/61 against 15/74: holds | 0.882, arm − A -0.004 [-0.008, -0.000], 0 under 0.5: holds | +0.066 [+0.013, +0.121]: holds | – | no |
| StW331pk | 1.21 s; − HtW331 -3.982 [-4.079, -3.892]: holds | 78 against 79 of 81: holds | facts 78 against 74 of 81; codes 17 against 17 of 18: holds | -2.030 [-2.454, -1.606]: holds | 8/59 against 15/74: holds | 0.886, arm − A -0.000 [-0.004, +0.004], 0 under 0.5: holds | +0.061 [+0.003, +0.119]: holds | a phrase left silent in 1 of 90 clips: **fails** | no |
| StW331pkc | 1.21 s; − HtW331 -3.982 [-4.081, -3.892]: holds | 78 against 79 of 81: holds | facts 78 against 74 of 81; codes 17 against 17 of 18: holds | -1.985 [-2.409, -1.546]: holds | 10/61 against 15/74: holds | 0.885, arm − A -0.001 [-0.005, +0.003], 0 under 0.5: holds | +0.076 [+0.030, +0.126]: holds | a phrase left silent in 0 of 18 clips: holds | yes |

*The arm this round judges is StW331pkc (the round's choice file, written before its audio); the others are references.*

**v3_gu_male_en_ta, the third line: carried: StW331pkc (passing: StW331pkc).**

| arm | facts | 15–25 s | codes | marks with a pause | unmarked pauses per reply | places inside a fact with a pause | unmarked pauses per 15–25 s message | seconds | seconds to generate | generation, 15–25 s (s) | similarity to the served prompt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 74/81 | 76/81 | 17/18 | 140/152 = 0.92 | 3.76 | 15/74 | 6.46 | 16.1 | 1.70 | 4.71 | 0.886 |
| HtW331 | 80/81 | 79/81 | 14/18 | 155/157 = 0.99 | 2.55 | 12/61 | 7.17 | 16.4 | 3.15 | 5.19 | 0.882 |
| StW331pk | 78/81 | 78/81 | 17/18 | 155/158 = 0.98 | 1.73 | 8/59 | 3.21 | 16.3 | 4.35 | 8.19 | 0.886 |
| StW331pkc | 78/81 | 78/81 | 17/18 | 157/158 = 0.99 | 1.77 | 10/61 | 3.42 | 16.3 | 4.35 | 8.21 | 0.885 |

**hi, v3_bn_male_bn_hi, the tightened prompt with the push towards the text (run prosody_hi_served_replicate_01, 199475.cluster)**

| arm | L first audio, 15–25 s | M1 facts, 15–25 s, against HtW331 | P1 facts and codes, against A | P2 unmarked pauses per reply, arm − A | P3 places inside a fact with a pause | P4 speaker similarity to the served prompt | S4 marks with a pause, arm − A | S5 every phrase spoken | all hold |
|---|---|---|---|---|---|---|---|---|---|
| HtW331 | – | – | facts 81 against 81 of 81; codes 18 against 18 of 18: holds | -0.136 [-0.455, +0.167]: **fails** | 0/128 against 5/86: holds | 0.889, arm − A -0.013 [-0.022, -0.004], 0 under 0.5: holds | -0.018 [-0.066, +0.030]: holds | – | no |
| StW331pk | 1.04 s; − HtW331 -2.420 [-2.464, -2.371]: holds | 80 against 81 of 81: holds | facts 81 against 81 of 81; codes 15 against 18 of 18: **fails** | -0.288 [-0.561, -0.015]: holds | 0/105 against 5/86: holds | 0.906, arm − A +0.004 [+0.000, +0.009], 0 under 0.5: holds | -0.008 [-0.053, +0.038]: holds | a phrase left silent in 0 of 90 clips: holds | no |
| StW331pkc | 1.04 s; − HtW331 -2.420 [-2.465, -2.371]: holds | 81 against 81 of 81: holds | facts 81 against 81 of 81; codes 18 against 18 of 18: holds | -0.288 [-0.561, -0.030]: holds | 0/107 against 5/86: holds | 0.906, arm − A +0.004 [+0.000, +0.008], 0 under 0.5: holds | -0.008 [-0.053, +0.038]: holds | a phrase left silent in 0 of 18 clips: holds | yes |

*The arm this round judges is StW331pkc (the round's choice file, written before its audio); the others are references.*

**v3_bn_male_bn_hi, the third line: carried: StW331pkc (passing: StW331pkc).**

| arm | facts | 15–25 s | codes | marks with a pause | unmarked pauses per reply | places inside a fact with a pause | unmarked pauses per 15–25 s message | seconds | seconds to generate | generation, 15–25 s (s) | similarity to the served prompt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 81/81 | 80/81 | 18/18 | 138/144 = 0.96 | 0.56 | 5/86 | 1.62 | 10.5 | 1.32 | 1.86 | 0.902 |
| HtW331 | 81/81 | 81/81 | 18/18 | 133/142 = 0.94 | 0.42 | 0/128 | 1.17 | 10.6 | 2.34 | 3.46 | 0.889 |
| StW331pk | 81/81 | 80/81 | 15/18 | 136/143 = 0.95 | 0.27 | 0/105 | 0.46 | 10.2 | 3.31 | 5.99 | 0.906 |
| StW331pkc | 81/81 | 81/81 | 18/18 | 138/145 = 0.95 | 0.27 | 0/107 | 0.46 | 10.2 | 3.31 | 5.99 | 0.906 |

**hi, v3_gu_female_en_hi, the tightened prompt with the push towards the text (run prosody_hi_served_replicate_01, 199475.cluster)**

| arm | L first audio, 15–25 s | M1 facts, 15–25 s, against HtW331 | P1 facts and codes, against A | P2 unmarked pauses per reply, arm − A | P3 places inside a fact with a pause | P4 speaker similarity to the served prompt | S4 marks with a pause, arm − A | S5 every phrase spoken | all hold |
|---|---|---|---|---|---|---|---|---|---|
| HtW331 | – | – | facts 80 against 81 of 81; codes 17 against 18 of 18: holds | -3.000 [-3.576, -2.439]: holds | 5/63 against 20/106: holds | 0.827, arm − A -0.026 [-0.033, -0.018], 0 under 0.5: **fails** | +0.008 [-0.015, +0.033]: holds | – | no |
| StW331pk | 0.96 s; − HtW331 -2.314 [-2.372, -2.250]: holds | 80 against 80 of 81: holds | facts 81 against 81 of 81; codes 17 against 18 of 18: holds | -2.985 [-3.470, -2.485]: holds | 4/55 against 20/106: holds | 0.854, arm − A +0.001 [-0.004, +0.005], 0 under 0.5: holds | +0.003 [-0.028, +0.033]: holds | a phrase left silent in 0 of 90 clips: holds | yes |
| StW331pkc | 0.96 s; − HtW331 -2.315 [-2.372, -2.252]: holds | 81 against 80 of 81: holds | facts 81 against 81 of 81; codes 18 against 18 of 18: holds | -3.046 [-3.515, -2.546]: holds | 4/53 against 20/106: holds | 0.855, arm − A +0.001 [-0.003, +0.005], 0 under 0.5: holds | +0.003 [-0.030, +0.030]: holds | a phrase left silent in 0 of 18 clips: holds | yes |

*The arm this round judges is StW331pkc (the round's choice file, written before its audio); the others are references.*

**v3_gu_female_en_hi, the third line: carried: StW331pkc (passing: StW331pkc).**

| arm | facts | 15–25 s | codes | marks with a pause | unmarked pauses per reply | places inside a fact with a pause | unmarked pauses per 15–25 s message | seconds | seconds to generate | generation, 15–25 s (s) | similarity to the served prompt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 81/81 | 81/81 | 18/18 | 147/150 = 0.98 | 4.24 | 20/106 | 7.38 | 13.9 | 1.25 | 3.39 | 0.854 |
| HtW331 | 80/81 | 80/81 | 17/18 | 146/148 = 0.99 | 1.24 | 5/63 | 2.92 | 12.8 | 2.04 | 3.28 | 0.827 |
| StW331pk | 81/81 | 80/81 | 17/18 | 148/151 = 0.98 | 1.26 | 4/55 | 2.88 | 12.4 | 2.99 | 5.47 | 0.854 |
| StW331pkc | 81/81 | 81/81 | 18/18 | 148/151 = 0.98 | 1.20 | 4/53 | 3.04 | 12.5 | 3.00 | 5.48 | 0.854 |

**hi, v3_gu_male_en_hi, the tightened prompt with the push towards the text (run prosody_hi_served_replicate_01, 199475.cluster)**

| arm | L first audio, 15–25 s | M1 facts, 15–25 s, against HtW331 | P1 facts and codes, against A | P2 unmarked pauses per reply, arm − A | P3 places inside a fact with a pause | P4 speaker similarity to the served prompt | S4 marks with a pause, arm − A | S5 every phrase spoken | all hold |
|---|---|---|---|---|---|---|---|---|---|
| HtW331 | – | – | facts 81 against 79 of 81; codes 17 against 17 of 18: holds | -1.015 [-1.318, -0.712]: holds | 0/40 against 7/54: holds | 0.914, arm − A +0.003 [+0.001, +0.005], 0 under 0.5: holds | +0.018 [-0.013, +0.051]: holds | – | yes |
| StW331pk | 1.08 s; − HtW331 -3.074 [-3.152, -2.990]: holds | 81 against 80 of 81: holds | facts 79 against 79 of 81; codes 18 against 17 of 18: holds | -1.121 [-1.515, -0.742]: holds | 2/47 against 7/54: holds | 0.916, arm − A +0.004 [+0.001, +0.007], 0 under 0.5: holds | +0.018 [-0.010, +0.045]: holds | a phrase left silent in 0 of 90 clips: holds | yes |
| StW331pkc | 1.08 s; − HtW331 -3.074 [-3.152, -2.991]: holds | 81 against 80 of 81: holds | facts 79 against 79 of 81; codes 18 against 17 of 18: holds | -1.121 [-1.546, -0.712]: holds | 2/46 against 7/54: holds | 0.916, arm − A +0.005 [+0.002, +0.008], 0 under 0.5: holds | +0.018 [-0.010, +0.045]: holds | a phrase left silent in 0 of 18 clips: holds | yes |

*The arm this round judges is StW331pkc (the round's choice file, written before its audio); the others are references.*

**v3_gu_male_en_hi, the third line: carried: StW331pkc (passing: StW331pkc).**

| arm | facts | 15–25 s | codes | marks with a pause | unmarked pauses per reply | places inside a fact with a pause | unmarked pauses per 15–25 s message | seconds | seconds to generate | generation, 15–25 s (s) | similarity to the served prompt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 79/81 | 80/81 | 17/18 | 142/148 = 0.96 | 1.77 | 7/54 | 3.21 | 14.1 | 1.39 | 3.72 | 0.911 |
| HtW331 | 81/81 | 80/81 | 17/18 | 145/148 = 0.98 | 0.76 | 0/40 | 2.12 | 14.8 | 2.60 | 4.15 | 0.915 |
| StW331pk | 79/81 | 81/81 | 18/18 | 143/146 = 0.98 | 0.65 | 2/47 | 1.25 | 14.6 | 3.68 | 6.82 | 0.916 |
| StW331pkc | 79/81 | 81/81 | 18/18 | 143/146 = 0.98 | 0.65 | 2/46 | 1.25 | 14.6 | 3.68 | 6.83 | 0.916 |

## The ninth stage: the voice-anchored order against the eighth stage's (N1) and what is carried

| voice | arm (run) | against (run) | similarity, paired | N1 (lower end above 0) |
|---|---|---|---|---|

Choice (README, ninth stage):


**Held-out round.** slow prompts, hi: 3 of 3 voices, holds; slow prompts, ta: 1 of 3 voices, does not hold.

