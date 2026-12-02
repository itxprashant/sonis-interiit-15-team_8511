# Results — emotion LoRA EA4B / EA4H (folder 31)

All measures are automatic; there was no listening test. Each table is built from `results/per_clip.csv` with
`code/analysis/summarise.py`: `python code/analysis/summarise.py results/per_clip.csv` prints exactly the tables below.

**Panel.** 72 (sentence, enrollment) pairs:
- 36 sentences: English, Hindi and Tamil, 3 per language for each of neutral, happy, angry and sad.
- Each sentence is read by 2 of 24 enrollees (8 per enrollment language). Each enrollee reads in all three target
  languages, so most pairs are cross-lingual.
- 54 pairs request happy, angry or sad (the "emotional" rows); 18 request neutral.
- One fixed seed per pair, the same for every system.

**Measures**, against the raw enrollment:
- WavLM-SV and ECAPA: cosine similarity.
- CER: Whisper-large-v3 forced to the target language; NFC, with punctuation and spaces removed.
- judge: the team's emotion judge (WavLM-large layers plus linear heads, `code/eval/b1_delivery_eval.py`), the score of
  the requested emotion. The E4 stage TRAINS AGAINST THIS JUDGE, so it is not an independent measure.
- emotion2vec+: emotion2vec+ large with its own 9-way head (`code/analysis/e2v_score.py`). It was not trained on our data
  and not used in training. Two columns: its probability of the requested emotion, and whether the requested emotion is
  its top class.

CI = paired bootstrap over pairs, 1,000 replicates, seed 0, percentile 95 %.

**Generators.**
- `a_gop` = the delta on Part 2's shipped generator, the base the deltas were trained on (re-run for this folder).
- `c3` = the delta on the round-3 c3 generator: the benchmark as it was run. Its loader ignored the base recorded in the
  delta (see the README).
- `zero_shot` = plain OmniVoice, the panel's reference.

`g1` / `g2` = emotion guidance 1 / 2; these were measured on c3 only.

| system | generator | rows | n | WavLM-SV | ECAPA | CER | judge, requested emotion | emotion2vec+, requested emotion | emotion2vec+ top = requested |
|---|---|---|---|---|---|---|---|---|---|
| plain_omnivoice | zero_shot | emotional | 54 | 0.969 | 0.750 | 0.040 | 0.121 | 0.169 | 0.167 |
| plain_omnivoice | zero_shot | neutral tag | 18 | 0.958 | 0.731 | 0.064 | - | - | - |
| EA4BP_100 | a_gop | emotional | 54 | 0.956 | 0.707 | 0.033 | 0.412 | 0.511 | 0.500 |
| EA4BP_100 | a_gop | neutral tag | 18 | 0.953 | 0.778 | 0.095 | - | - | - |
| EA4BP_100 | c3 | emotional | 54 | 0.960 | 0.717 | 0.026 | 0.403 | 0.516 | 0.537 |
| EA4BP_100 | c3 | neutral tag | 18 | 0.943 | 0.766 | 0.068 | - | - | - |
| EA4BP_100g1 | c3 | emotional | 54 | 0.946 | 0.629 | 0.024 | 0.571 | 0.771 | 0.778 |
| EA4BP_100g1 | c3 | neutral tag | 18 | 0.943 | 0.766 | 0.068 | - | - | - |
| EA4BP_100g2 | c3 | emotional | 54 | 0.929 | 0.586 | 0.037 | 0.636 | 0.868 | 0.852 |
| EA4BP_100g2 | c3 | neutral tag | 18 | 0.943 | 0.766 | 0.068 | - | - | - |
| EA4H_100 | a_gop | emotional | 54 | 0.966 | 0.749 | 0.030 | 0.252 | 0.284 | 0.278 |
| EA4H_100 | a_gop | neutral tag | 18 | 0.950 | 0.772 | 0.062 | - | - | - |
| EA4H_100 | c3 | emotional | 54 | 0.966 | 0.747 | 0.031 | 0.251 | 0.295 | 0.296 |
| EA4H_100 | c3 | neutral tag | 18 | 0.947 | 0.773 | 0.070 | - | - | - |
| EA4H_100g1 | c3 | emotional | 54 | 0.960 | 0.698 | 0.042 | 0.359 | 0.433 | 0.407 |
| EA4H_100g1 | c3 | neutral tag | 18 | 0.947 | 0.773 | 0.070 | - | - | - |
| EA4H_100g2 | c3 | emotional | 54 | 0.947 | 0.640 | 0.034 | 0.451 | 0.642 | 0.648 |
| EA4H_100g2 | c3 | neutral tag | 18 | 0.947 | 0.773 | 0.070 | - | - | - |

Paired differences on the 54 emotional pairs, mean [95 % CI]:
| comparison | wavlm_sv | ecapa | cer | judge_requested | e2v_requested | e2v_hit |
|---|---|---|---|---|---|---|
| EA4BP_100 on a_gop - zero-shot | -0.013 [-0.022, -0.005] | -0.042 [-0.076, -0.008] | -0.007 [-0.017, +0.002] | +0.291 [+0.238, +0.350] | +0.342 [+0.221, +0.461] | +0.333 [+0.204, +0.463] |
| EA4BP_100 on c3 - zero-shot | -0.009 [-0.014, -0.004] | -0.033 [-0.063, -0.001] | -0.014 [-0.025, -0.005] | +0.282 [+0.231, +0.334] | +0.348 [+0.222, +0.469] | +0.370 [+0.222, +0.500] |
| EA4BP_100g1 on c3 - zero-shot | -0.023 [-0.033, -0.013] | -0.120 [-0.160, -0.078] | -0.016 [-0.027, -0.006] | +0.450 [+0.389, +0.517] | +0.602 [+0.475, +0.717] | +0.611 [+0.481, +0.741] |
| EA4BP_100g2 on c3 - zero-shot | -0.039 [-0.052, -0.028] | -0.163 [-0.205, -0.121] | -0.003 [-0.015, +0.010] | +0.516 [+0.455, +0.576] | +0.700 [+0.587, +0.807] | +0.685 [+0.556, +0.796] |
| EA4H_100 on a_gop - zero-shot | -0.003 [-0.007, +0.001] | -0.000 [-0.020, +0.021] | -0.009 [-0.023, +0.002] | +0.132 [+0.107, +0.156] | +0.115 [+0.025, +0.207] | +0.111 [+0.000, +0.222] |
| EA4H_100 on c3 - zero-shot | -0.003 [-0.007, +0.001] | -0.002 [-0.023, +0.018] | -0.009 [-0.019, +0.002] | +0.130 [+0.106, +0.153] | +0.126 [+0.026, +0.232] | +0.130 [+0.019, +0.259] |
| EA4H_100g1 on c3 - zero-shot | -0.009 [-0.015, -0.004] | -0.052 [-0.082, -0.021] | +0.002 [-0.014, +0.022] | +0.239 [+0.202, +0.280] | +0.264 [+0.143, +0.381] | +0.241 [+0.111, +0.370] |
| EA4H_100g2 on c3 - zero-shot | -0.022 [-0.029, -0.015] | -0.109 [-0.142, -0.074] | -0.006 [-0.022, +0.009] | +0.331 [+0.289, +0.371] | +0.473 [+0.335, +0.599] | +0.481 [+0.333, +0.630] |

Paired differences on the 18 neutral-tag pairs (system read with the neutral tag minus zero-shot), mean [95 % CI]:
| comparison | wavlm_sv | ecapa | cer |
|---|---|---|---|
| EA4BP_100 on a_gop - zero-shot (n=18) | -0.005 [-0.012, +0.001] | +0.047 [+0.026, +0.070] | +0.030 [+0.007, +0.058] |
| EA4BP_100 on c3 - zero-shot (n=18) | -0.015 [-0.024, -0.006] | +0.035 [+0.006, +0.063] | +0.004 [-0.037, +0.035] |
| EA4H_100 on a_gop - zero-shot (n=18) | -0.007 [-0.017, +0.000] | +0.041 [+0.021, +0.063] | -0.002 [-0.041, +0.021] |
| EA4H_100 on c3 - zero-shot (n=18) | -0.011 [-0.024, +0.001] | +0.042 [+0.015, +0.064] | +0.006 [-0.003, +0.019] |

Per language, the 18 emotional pairs of each target language: judge / emotion2vec+ top = requested:
| system | generator | en | hi | ta |
|---|---|---|---|---|
| plain_omnivoice | zero_shot | 0.116 / 0.28 | 0.143 / 0.17 | 0.103 / 0.06 |
| EA4BP_100 | a_gop | 0.434 / 0.61 | 0.419 / 0.44 | 0.384 / 0.44 |
| EA4BP_100 | c3 | 0.444 / 0.72 | 0.415 / 0.50 | 0.350 / 0.39 |
| EA4H_100 | a_gop | 0.264 / 0.56 | 0.244 / 0.11 | 0.250 / 0.17 |
| EA4H_100 | c3 | 0.260 / 0.50 | 0.251 / 0.17 | 0.241 / 0.22 |

Same delta and mode on the shipped generator (a_gop) minus on c3, mean [95 % CI]:
| comparison | wavlm_sv | ecapa | cer | judge_requested | e2v_requested | e2v_hit |
|---|---|---|---|---|---|---|
| EA4BP_100: a_gop - c3 (emotional, n=54) | -0.004 [-0.009, +0.000] | -0.009 [-0.019, -0.000] | +0.007 [+0.001, +0.014] | +0.009 [-0.013, +0.033] | -0.005 [-0.101, +0.089] | -0.037 [-0.148, +0.074] |
| EA4BP_100: a_gop - c3 (neutral tag, n=18) | +0.010 [+0.005, +0.016] | +0.012 [-0.011, +0.045] | +0.027 [+0.005, +0.059] | - | - | - |
| EA4H_100: a_gop - c3 (emotional, n=54) | +0.001 [-0.002, +0.004] | +0.002 [-0.007, +0.010] | -0.001 [-0.008, +0.005] | +0.002 [-0.020, +0.022] | -0.011 [-0.080, +0.056] | -0.019 [-0.111, +0.056] |
| EA4H_100: a_gop - c3 (neutral tag, n=18) | +0.003 [-0.006, +0.014] | -0.001 [-0.024, +0.030] | -0.009 [-0.045, +0.013] | - | - | - |
