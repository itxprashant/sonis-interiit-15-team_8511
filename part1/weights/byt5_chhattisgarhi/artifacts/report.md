# Post-ASR results

3a level `fold`; English lexicon 301 entries.

ByT5 change cap, chosen on dev (light WER): no ByT5 0.4295, τ=0.05 0.4240, τ=0.1 0.4114, τ=0.15 0.4029, τ=0.2 0.3982, τ=0.3 0.3938, τ=1.0 0.3907 → **τ = 1.0**

## dev (2144 clips)

| system | raw WER | raw CER | light WER | light CER | fold WER | fold CER | exact |
|---|---|---|---|---|---|---|---|
| ASR output | 0.4989 | 0.2158 | 0.4491 | 0.2039 | 0.3781 | 0.1761 | 0.039 |
| + 3a | 0.4761 | 0.2036 | 0.4295 | 0.1958 | 0.3781 | 0.1761 | 0.040 |
| + 3a + ByT5, no cap | 0.4192 | 0.1836 | 0.3901 | 0.1792 | 0.3403 | 0.1607 | 0.048 |
| + 3a + ByT5, cap τ=1.0 (final) | 0.4196 | 0.1849 | 0.3907 | 0.1806 | 0.3411 | 0.1621 | 0.048 |

| vs. ASR output (light) | dWER | 95% CI (speaker bootstrap) | clips better / worse |
|---|---|---|---|
| + 3a | -0.0196 | [-0.0261, -0.0131] | 607 / 269 |
| + 3a + ByT5, no cap | -0.0590 | [-0.0732, -0.0462] | 1090 / 446 |
| + 3a + ByT5, cap τ=1.0 (final) | -0.0584 | [-0.0725, -0.0455] | 1073 / 446 |

## test (1941 clips)

| system | raw WER | raw CER | light WER | light CER | fold WER | fold CER | exact |
|---|---|---|---|---|---|---|---|
| ASR output | 0.5007 | 0.2207 | 0.4531 | 0.2090 | 0.3806 | 0.1810 | 0.035 |
| + 3a | 0.4761 | 0.2070 | 0.4279 | 0.1986 | 0.3806 | 0.1810 | 0.041 |
| + 3a + ByT5, no cap | 0.4160 | 0.1859 | 0.3868 | 0.1814 | 0.3428 | 0.1653 | 0.054 |
| + 3a + ByT5, cap τ=1.0 (final) | 0.4163 | 0.1873 | 0.3876 | 0.1829 | 0.3436 | 0.1668 | 0.054 |

| vs. ASR output (light) | dWER | 95% CI (speaker bootstrap) | clips better / worse |
|---|---|---|---|
| + 3a | -0.0252 | [-0.0319, -0.0182] | 574 / 178 |
| + 3a + ByT5, no cap | -0.0662 | [-0.0804, -0.0531] | 1022 / 367 |
| + 3a + ByT5, cap τ=1.0 (final) | -0.0654 | [-0.0797, -0.0523] | 1002 / 367 |

## Stage 4: English words in Latin (test, scored against references with annotated English words in Latin)

| output | light WER | light CER |
|---|---|---|
| final, Devanagari only | 0.4420 | 0.2649 |
| final + English in Latin | 0.4037 | 0.2141 |
