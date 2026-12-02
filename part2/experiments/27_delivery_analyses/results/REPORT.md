# Delivery analyses of the final Part 2 system (inference + analysis only)

Final system = GOP-loss OmniVoice + adapter blend-back 0.75 + separate guidance (enrollment 3, donor 0.5), trained Seed-VC, current bank. All numbers are predicted measures (Whisper-large-v3 CER, WavLM-SV, pYIN pitch, emotion2vec-plus-large, a WavLM probe); **no listening test was run**. CIs: PS Appendix A bootstrap (1000 replicates, 95%) over items, paired where stated.

## Expressive prosody (Hindi; 8 enrollees x 60 sentences written for this test)

| system | terminal rise, statement (st) | terminal rise, question (st) | question - statement, paired | particle/filler hit rate | CER (all) | WavLM-SV |
|---|---|---|---|---|---|---|
| final | -0.58 | -1.35 | -0.826 [-1.600, -0.107] (n=237) | 0.988 [0.971, 1.000] | 0.067 | 0.936 |
| OmniVoice zero-shot (enrollment only) | -1.56 | -0.51 | +1.059 [+0.523, +1.601] (n=239) | 0.929 [0.892, 0.958] | 0.078 | 0.937 |

Question-minus-statement rise, final minus zero-shot (paired): -1.818 [-2.739, -0.889] (n=236) semitones.
Terminal rise = median pitch of the last 20% of voiced frames minus the median of the rest, in semitones. Hit = every particle/filler string of the sentence appears in the Whisper transcript.

## Controllable pace (120 v4b hi/ta items, final system)

| requested speed | articulation rate (chars/s) | ratio vs 1.0, paired | CER | WavLM-SV |
|---|---|---|---|---|
| 0.8 | 6.52 | 0.865 [0.849, 0.880] (n=120) | 0.099 | 0.960 |
| 1.0 | 7.53 | 1.000 [1.000, 1.000] (n=120) | 0.103 | 0.961 |
| 1.25 | 8.84 | 1.174 [1.158, 1.191] (n=120) | 0.107 | 0.957 |
- speed 0.8 minus 1.0, cer: -0.004 [-0.016, +0.009] (n=120)
- speed 0.8 minus 1.0, sim: -0.001 [-0.005, +0.002] (n=120)
- speed 1.25 minus 1.0, cer: +0.005 [-0.009, +0.018] (n=120)
- speed 1.25 minus 1.0, sim: -0.005 [-0.008, -0.002] (n=120)

## Controllable tone (120 v4b hi/ta items, final system; donor = held-out Rasa emotion clip converted into the enrollee)

| tone (donor emotion) | emotion2vec 3-way accuracy | pitch mean (Hz) | pitch std (st) | loudness (dB) | articulation rate | CER | WavLM-SV |
|---|---|---|---|---|---|---|---|
| calm (neutral) | 0.917 | 180.9 | 2.63 | -20.7 | 7.58 | 0.096 | 0.958 |
| warm (happy) | 0.050 | 184.2 | 2.94 | -20.8 | 7.42 | 0.106 | 0.959 |
| urgent (fearful) | 0.050 | 177.5 | 2.79 | -20.5 | 7.74 | 0.098 | 0.958 |
- warm minus calm, f0_mean: +3.306 [-0.511, +7.893] (n=120)
- warm minus calm, f0_std_st: +0.311 [-0.048, +0.678] (n=120)
- warm minus calm, loud_db: -0.094 [-0.329, +0.134] (n=120)
- warm minus calm, artic_rate: -0.158 [-0.276, -0.047] (n=120)
- warm minus calm, cer: +0.010 [-0.002, +0.022] (n=120)
- warm minus calm, sim: +0.001 [-0.001, +0.004] (n=120)
- warm minus calm, p3_happy: -0.003 [-0.033, +0.028] (n=120)
- urgent minus calm, f0_mean: -3.393 [-9.224, +1.519] (n=120)
- urgent minus calm, f0_std_st: +0.156 [-0.258, +0.581] (n=120)
- urgent minus calm, loud_db: +0.212 [-0.025, +0.428] (n=120)
- urgent minus calm, artic_rate: +0.160 [+0.070, +0.252] (n=120)
- urgent minus calm, cer: +0.002 [-0.007, +0.013] (n=120)
- urgent minus calm, sim: -0.000 [-0.003, +0.003] (n=120)
- urgent minus calm, p3_fearful: +0.021 [-0.008, +0.059] (n=120)

emotion2vec on the donors themselves (sanity): Rasa source clips 3-way accuracy 0.500 (n=72), after Seed-VC conversion 0.347 (n=72). Chance = 0.333.

## Conversational vs read (probe trained on Rasa conversational vs read styles, same actors)

Rasa probe (CONV = 1 vs BOOK/NEWS/WIKI = 0): train n=2400 (hi+ta), test n=600
test accuracy 0.945, AUC 0.987
  hi: accuracy 0.953, AUC 0.992
  ta: accuracy 0.937, AUC 0.984


| set | system | P(conversational) | pitch range (st) | pause rate (/s) | articulation rate | n |
|---|---|---|---|---|---|---|
| v4b | S0_zs | 0.190 | 8.84 | 0.176 | 7.61 | 240 |
| v4b | S7_nn_nn | 0.112 | 8.83 | 0.157 | 7.54 | 240 |
| v4b | S9_gop_nn | 0.157 | 8.53 | 0.162 | 7.54 | 240 |
| v4b | P_G_beta075 | 0.138 | 7.80 | 0.172 | 7.50 | 240 |
| v4b | P_G_beta075_g | 0.139 | 8.94 | 0.161 | 7.45 | 240 |
| dev24 | P_t_g_v3_d0 | 0.141 | 7.46 | 0.155 | 7.67 | 240 |
| dev24 | P_t_g_v3_d05 | 0.155 | 7.11 | 0.159 | 7.67 | 240 |
| dev24 | P_t_g_v3_d1 | 0.136 | 7.38 | 0.150 | 7.67 | 240 |
| dev24 | P_u_g_v3_d0 | 0.224 | 7.13 | 0.202 | 7.79 | 240 |
| dev24 | P_u_g_v3_d05 | 0.223 | 6.66 | 0.158 | 7.81 | 240 |
| dev24 | P_u_g_v3_d1 | 0.223 | 6.75 | 0.180 | 7.75 | 240 |
| real | enrollment | 0.112 | 5.40 | 0.236 | 9.47 | 12 |

- v4b: P_G_beta075_g minus S0_zs, P(conversational): -0.051 [-0.081, -0.023] (n=240)
- v4b: P_G_beta075_g minus P_G_beta075, P(conversational): +0.001 [-0.023, +0.023] (n=240)
- v4b: S7_nn_nn minus S0_zs, P(conversational): -0.078 [-0.122, -0.035] (n=240)
- dev24: P_t_g_v3_d05 minus P_t_g_v3_d0, P(conversational): +0.014 [-0.019, +0.046] (n=240)
- dev24: P_t_g_v3_d1 minus P_t_g_v3_d0, P(conversational): -0.005 [-0.036, +0.024] (n=240)
- dev24: P_u_g_v3_d05 minus P_u_g_v3_d0, P(conversational): -0.001 [-0.032, +0.029] (n=240)
- dev24: P_u_g_v3_d1 minus P_u_g_v3_d0, P(conversational): -0.001 [-0.032, +0.031] (n=240)

