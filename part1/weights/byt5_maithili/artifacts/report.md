# Post-ASR results

3a level `fold`; English lexicon 414 entries.

ByT5 change cap, chosen on dev (light WER): no ByT5 0.4662, τ=0.05 0.4553, τ=0.1 0.4070, τ=0.15 0.3491, τ=0.2 0.3112, τ=0.3 0.2940, τ=1.0 0.2970 → **τ = 0.3**

## dev (1917 clips)

| system | raw WER | raw CER | light WER | light CER | fold WER | fold CER | exact |
|---|---|---|---|---|---|---|---|
| ASR output | 0.5451 | 0.1944 | 0.4969 | 0.1810 | 0.4193 | 0.1459 | 0.006 |
| + 3a | 0.5071 | 0.1799 | 0.4662 | 0.1722 | 0.4193 | 0.1459 | 0.010 |
| + 3a + ByT5, no cap | 0.3303 | 0.1333 | 0.2977 | 0.1264 | 0.2384 | 0.1065 | 0.044 |
| + 3a + ByT5, cap τ=0.3 (final) | 0.3271 | 0.1274 | 0.2940 | 0.1205 | 0.2351 | 0.1008 | 0.044 |

| vs. ASR output (light) | dWER | 95% CI (speaker bootstrap) | clips better / worse |
|---|---|---|---|
| + 3a | -0.0307 | [-0.0345, -0.0267] | 793 / 171 |
| + 3a + ByT5, no cap | -0.1991 | [-0.2158, -0.1826] | 1627 / 105 |
| + 3a + ByT5, cap τ=0.3 (final) | -0.2028 | [-0.2189, -0.1872] | 1629 / 95 |

## test (1682 clips)

| system | raw WER | raw CER | light WER | light CER | fold WER | fold CER | exact |
|---|---|---|---|---|---|---|---|
| ASR output | 0.5282 | 0.1889 | 0.4791 | 0.1764 | 0.4024 | 0.1414 | 0.009 |
| + 3a | 0.4873 | 0.1746 | 0.4472 | 0.1672 | 0.4024 | 0.1414 | 0.010 |
| + 3a + ByT5, no cap | 0.3147 | 0.1261 | 0.2847 | 0.1202 | 0.2285 | 0.1017 | 0.036 |
| + 3a + ByT5, cap τ=0.3 (final) | 0.3132 | 0.1217 | 0.2828 | 0.1157 | 0.2272 | 0.0971 | 0.035 |

| vs. ASR output (light) | dWER | 95% CI (speaker bootstrap) | clips better / worse |
|---|---|---|---|
| + 3a | -0.0319 | [-0.0363, -0.0278] | 731 / 166 |
| + 3a + ByT5, no cap | -0.1943 | [-0.2102, -0.1789] | 1448 / 85 |
| + 3a + ByT5, cap τ=0.3 (final) | -0.1963 | [-0.2115, -0.1820] | 1441 / 80 |

## Stage 4: English words in Latin (test, scored against references with annotated English words in Latin)

| output | light WER | light CER |
|---|---|---|
| final, Devanagari only | 0.3502 | 0.2110 |
| final + English in Latin | 0.3008 | 0.1476 |
