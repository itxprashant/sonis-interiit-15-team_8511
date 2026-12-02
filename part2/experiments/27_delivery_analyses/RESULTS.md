# 27 -- Results (`results/REPORT.md`)

System codes in `results/REPORT.md`: P_G_beta075_g = the then-final blend-recipe system; S0_zs = OmniVoice zero-shot;
S7_nn_nn / S9_gop_nn = round-2 trained cascades without / with the GOP loss; P_G_beta075 = GOP model with blend-back but
no guidance; P_t_* / P_u_* = trained / untrained OmniVoice in the donor-weight grid. Predicted measures; no listening test.


| analysis | final system | OmniVoice zero-shot | paired difference |
|---|---|---|---|
| terminal rise, question - statement (st, Hindi) | -0.826 [-1.600, -0.107] (n=237) | +1.059 [+0.523, +1.601] (n=239) | -1.818 [-2.739, -0.889] (n=236) |
| particle / filler hit rate | 0.988 [0.971, 1.000] | 0.929 [0.892, 0.958] | -- |
| CER (prosody set) | 0.067 | 0.078 | -- |
| WavLM-SV (prosody set) | 0.936 | 0.937 | -- |

| requested speed | articulation rate (chars/s) | ratio vs 1.0 | CER | WavLM-SV |
|---|---|---|---|---|
| 0.8 | 6.52 | 0.865 [0.849, 0.880] | 0.099 | 0.960 |
| 1.0 | 7.53 | 1.000 | 0.103 | 0.961 |
| 1.25 | 8.84 | 1.174 [1.158, 1.191] | 0.107 | 0.957 |
(n = 120; speed 1.25 - 1.0 WavLM-SV -0.005 [-0.008, -0.002], CER +0.005 [-0.009, +0.018])

| tone (donor emotion) | emotion2vec 3-way accuracy | CER | WavLM-SV |
|---|---|---|---|
| calm (neutral) | 0.917 | 0.096 | 0.958 |
| warm (happy) | 0.050 | 0.106 | 0.959 |
| urgent (fearful) | 0.050 | 0.098 | 0.958 |

Conversational probe P(conversational), v4b hi/ta (n = 240): zero-shot 0.190, round-2 cascade 0.112, final 0.139; real
enrollments 0.112 (n = 12).
