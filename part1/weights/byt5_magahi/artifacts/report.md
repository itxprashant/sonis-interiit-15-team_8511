# Post-ASR results

3a level `aggressive`; English lexicon 165 entries.

ByT5 change cap, chosen on dev (light WER): no ByT5 0.2961, τ=0.05 0.2836, τ=0.1 0.2851, τ=0.15 0.2842, τ=0.2 0.2842, τ=0.3 0.2840, τ=1.0 0.2868 → **τ = 0.05**

## dev (584 clips)

| system | raw WER | raw CER | light WER | light CER | fold WER | fold CER | exact |
|---|---|---|---|---|---|---|---|
| ASR output | 0.3445 | 0.1315 | 0.2984 | 0.1135 | 0.2463 | 0.0966 | 0.094 |
| + 3a | 0.3375 | 0.1254 | 0.2961 | 0.1130 | 0.2463 | 0.0966 | 0.098 |
| + 3a + ByT5, no cap | 0.3325 | 0.1268 | 0.2868 | 0.1150 | 0.2335 | 0.0982 | 0.101 |
| + 3a + ByT5, cap τ=0.05 (final) | 0.3290 | 0.1235 | 0.2836 | 0.1116 | 0.2326 | 0.0952 | 0.104 |

| vs. ASR output (light) | dWER | 95% CI (speaker bootstrap) | clips better / worse |
|---|---|---|---|
| + 3a | -0.0023 | [-0.0043, -0.0006] | 21 / 6 |
| + 3a + ByT5, no cap | -0.0117 | [-0.0207, -0.0021] | 132 / 75 |
| + 3a + ByT5, cap τ=0.05 (final) | -0.0148 | [-0.0201, -0.0096] | 109 / 51 |

## test (535 clips)

| system | raw WER | raw CER | light WER | light CER | fold WER | fold CER | exact |
|---|---|---|---|---|---|---|---|
| ASR output | 0.3300 | 0.1269 | 0.2843 | 0.1119 | 0.2360 | 0.0964 | 0.073 |
| + 3a | 0.3226 | 0.1213 | 0.2842 | 0.1119 | 0.2360 | 0.0964 | 0.079 |
| + 3a + ByT5, no cap | 0.3205 | 0.1241 | 0.2742 | 0.1145 | 0.2220 | 0.0980 | 0.073 |
| + 3a + ByT5, cap τ=0.05 (final) | 0.3163 | 0.1208 | 0.2727 | 0.1114 | 0.2218 | 0.0952 | 0.075 |

| vs. ASR output (light) | dWER | 95% CI (speaker bootstrap) | clips better / worse |
|---|---|---|---|
| + 3a | -0.0001 | [-0.0014, +0.0012] | 17 / 17 |
| + 3a + ByT5, no cap | -0.0100 | [-0.0183, -0.0010] | 117 / 88 |
| + 3a + ByT5, cap τ=0.05 (final) | -0.0115 | [-0.0182, -0.0047] | 98 / 66 |

## Stage 4: English words in Latin (test, scored against references with annotated English words in Latin)

| output | light WER | light CER |
|---|---|---|
| final, Devanagari only | 0.3427 | 0.2161 |
| final + English in Latin | 0.2999 | 0.1635 |
