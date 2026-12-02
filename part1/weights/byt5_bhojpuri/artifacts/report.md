# Post-ASR results

3a level `fold`; English lexicon 498 entries.

ByT5 change cap, chosen on dev (light WER): no ByT5 0.3185, τ=0.05 0.3066, τ=0.1 0.2942, τ=0.15 0.2905, τ=0.2 0.2886, τ=0.3 0.2886, τ=1.0 0.2896 → **τ = 0.2**

## dev (2744 clips)

| system | raw WER | raw CER | light WER | light CER | fold WER | fold CER | exact |
|---|---|---|---|---|---|---|---|
| ASR output | 0.4058 | 0.1403 | 0.3362 | 0.1241 | 0.2752 | 0.1045 | 0.040 |
| + 3a | 0.3709 | 0.1299 | 0.3185 | 0.1193 | 0.2752 | 0.1045 | 0.045 |
| + 3a + ByT5, no cap | 0.3319 | 0.1186 | 0.2896 | 0.1095 | 0.2437 | 0.0949 | 0.057 |
| + 3a + ByT5, cap τ=0.2 (final) | 0.3308 | 0.1176 | 0.2886 | 0.1085 | 0.2429 | 0.0938 | 0.057 |

| vs. ASR output (light) | dWER | 95% CI (speaker bootstrap) | clips better / worse |
|---|---|---|---|
| + 3a | -0.0176 | [-0.0212, -0.0141] | 744 / 277 |
| + 3a + ByT5, no cap | -0.0466 | [-0.0518, -0.0410] | 1333 / 411 |
| + 3a + ByT5, cap τ=0.2 (final) | -0.0476 | [-0.0527, -0.0423] | 1327 / 402 |

## test (2405 clips)

| system | raw WER | raw CER | light WER | light CER | fold WER | fold CER | exact |
|---|---|---|---|---|---|---|---|
| ASR output | 0.4109 | 0.1437 | 0.3407 | 0.1270 | 0.2852 | 0.1083 | 0.040 |
| + 3a | 0.3809 | 0.1341 | 0.3270 | 0.1230 | 0.2852 | 0.1083 | 0.044 |
| + 3a + ByT5, no cap | 0.3461 | 0.1252 | 0.3009 | 0.1151 | 0.2578 | 0.1008 | 0.061 |
| + 3a + ByT5, cap τ=0.2 (final) | 0.3461 | 0.1241 | 0.3007 | 0.1139 | 0.2576 | 0.0994 | 0.061 |

| vs. ASR output (light) | dWER | 95% CI (speaker bootstrap) | clips better / worse |
|---|---|---|---|
| + 3a | -0.0137 | [-0.0168, -0.0106] | 599 / 252 |
| + 3a + ByT5, no cap | -0.0398 | [-0.0452, -0.0344] | 1094 / 374 |
| + 3a + ByT5, cap τ=0.2 (final) | -0.0400 | [-0.0448, -0.0352] | 1079 / 368 |

## Stage 4: English words in Latin (test, scored against references with annotated English words in Latin)

| output | light WER | light CER |
|---|---|---|
| final, Devanagari only | 0.3627 | 0.2047 |
| final + English in Latin | 0.3081 | 0.1359 |
