# Part 2 evaluation, v4b (720 items): final pipeline, PS baseline (zero-shot OmniVoice)

Automatic measures only (no listening test). WavLM-SV = microsoft/wavlm-base-plus-sv cosine to the original enrollment; Whisper CER = openai/whisper-large-v3, language forced (Bhojpuri: Hindi, against the all-Devanagari text), PS normalisation; main-ASR CER = indic-transcribe-flex (hi, ta) / -core (bho) / Whisper (en); UTMOSv2 is a predicted MOS. 95 % CIs: PS Appendix A bootstrap over items (seed 0, 1,000 replicates, positions 24 / 974).

Systems: `final` = the final pipeline as evaluated (without the loudness stage and the smooth join, added later);

## Means with 95 % CI

| system | language | WavLM-SV (PS) | Whisper CER (PS) | main-ASR CER | Whisper CER vs romanized | ECAPA cosine | UTMOSv2 (predicted MOS) | duration (s) | n |
|---|---|---|---|---|---|---|---|---|---|
| final | hi | 0.953 [0.949, 0.957] | 0.102 [0.083, 0.121] | 0.032 [0.027, 0.039] |  | 0.706 [0.691, 0.721] | 2.621 [2.536, 2.701] | 5.524 [5.064, 5.960] | 120 |
| final | ta | 0.944 [0.939, 0.950] | 0.141 [0.116, 0.167] | 0.065 [0.054, 0.078] |  | 0.669 [0.652, 0.685] | 2.615 [2.523, 2.703] | 5.520 [4.956, 6.106] | 120 |
| final | en | 0.950 [0.944, 0.955] | 0.009 [0.004, 0.016] | 0.009 [0.004, 0.016] |  | 0.697 [0.681, 0.713] | 2.725 [2.630, 2.812] | 5.969 [5.455, 6.528] | 120 |
| final | bho | 0.954 [0.952, 0.957] | 0.209 [0.196, 0.222] | 0.147 [0.135, 0.160] | 0.212 [0.199, 0.226] | 0.716 [0.708, 0.723] | 2.595 [2.546, 2.641] | 5.817 [5.619, 6.025] | 360 |
| final | hi+ta+en | 0.949 [0.946, 0.952] | 0.084 [0.073, 0.095] | 0.035 [0.031, 0.041] |  | 0.691 [0.681, 0.700] | 2.653 [2.600, 2.701] | 5.671 [5.356, 5.972] | 360 |
| zero_shot | hi | 0.958 [0.954, 0.962] | 0.107 [0.092, 0.121] | 0.041 [0.034, 0.048] |  | 0.754 [0.739, 0.768] | 2.579 [2.491, 2.657] | 5.000 [4.567, 5.386] | 120 |
| zero_shot | ta | 0.957 [0.952, 0.961] | 0.131 [0.113, 0.152] | 0.057 [0.047, 0.068] |  | 0.757 [0.745, 0.769] | 2.556 [2.466, 2.640] | 6.011 [5.373, 6.735] | 120 |
| zero_shot | en | 0.963 [0.959, 0.967] | 0.014 [0.007, 0.022] | 0.014 [0.008, 0.022] |  | 0.769 [0.758, 0.780] | 2.754 [2.678, 2.833] | 5.247 [4.804, 5.760] | 120 |
| zero_shot | bho | 0.957 [0.955, 0.959] | 0.222 [0.210, 0.234] | 0.163 [0.152, 0.173] | 0.225 [0.213, 0.237] | 0.753 [0.746, 0.761] | 2.624 [2.581, 2.665] | 4.959 [4.774, 5.148] | 360 |
| zero_shot | hi+ta+en | 0.959 [0.957, 0.961] | 0.084 [0.075, 0.092] | 0.037 [0.032, 0.042] |  | 0.760 [0.753, 0.767] | 2.629 [2.580, 2.676] | 5.419 [5.125, 5.727] | 360 |
| round2_blend_final | hi | 0.960 [0.955, 0.964] | 0.096 [0.081, 0.111] | 0.033 [0.027, 0.040] |  | 0.767 [0.754, 0.779] | 2.627 [2.542, 2.709] | 5.639 [5.169, 6.088] | 120 |
| round2_blend_final | ta | 0.956 [0.951, 0.961] | 0.136 [0.116, 0.159] | 0.056 [0.048, 0.065] |  | 0.741 [0.730, 0.754] | 2.597 [2.522, 2.668] | 5.470 [4.902, 6.085] | 120 |
| round2_blend_final | en | 0.959 [0.954, 0.963] | 0.003 [0.001, 0.004] | 0.003 [0.001, 0.004] |  | 0.767 [0.755, 0.778] | 2.694 [2.610, 2.777] | 5.744 [5.309, 6.198] | 120 |
| round2_blend_final | bho | 0.960 [0.958, 0.962] | 0.203 [0.190, 0.215] | 0.137 [0.126, 0.147] | 0.206 [0.194, 0.218] | 0.766 [0.760, 0.773] | 2.618 [2.573, 2.663] | 5.430 [5.247, 5.619] | 360 |
| round2_blend_final | hi+ta+en | 0.958 [0.956, 0.961] | 0.078 [0.069, 0.087] | 0.031 [0.027, 0.034] |  | 0.758 [0.751, 0.765] | 2.639 [2.591, 2.690] | 5.618 [5.325, 5.907] | 360 |

## Paired differences (system - baseline, same items)

| comparison | tgt | measure | system | baseline | diff [95 % CI] | n | verdict |
|---|---|---|---|---|---|---|---|
| final vs zero_shot | bho | WavLM-SV (PS) | 0.954 | 0.957 | -0.0025 [-0.0045, -0.0004] | 360 | worse |
| final vs zero_shot | bho | Whisper CER (PS) | 0.209 | 0.222 | -0.0125 [-0.0228, -0.0020] | 360 | better |
| final vs zero_shot | bho | main-ASR CER | 0.147 | 0.163 | -0.0152 [-0.0238, -0.0059] | 360 | better |
| final vs zero_shot | bho | Whisper CER vs romanized | 0.212 | 0.225 | -0.0125 [-0.0222, -0.0022] | 360 | better |
| final vs zero_shot | bho | ECAPA cosine | 0.716 | 0.753 | -0.0375 [-0.0443, -0.0310] | 360 | worse |
| final vs zero_shot | bho | UTMOSv2 (predicted MOS) | 2.595 | 2.624 | -0.0290 [-0.0775, +0.0176] | 360 | n.s. |
| final vs zero_shot | bho | duration (s) | 5.817 | 4.959 | +0.8584 [+0.7558, +0.9589] | 360 |  |
| final vs zero_shot | en | WavLM-SV (PS) | 0.950 | 0.963 | -0.0131 [-0.0174, -0.0092] | 120 | worse |
| final vs zero_shot | en | Whisper CER (PS) | 0.009 | 0.014 | -0.0048 [-0.0117, +0.0017] | 120 | n.s. |
| final vs zero_shot | en | main-ASR CER | 0.009 | 0.014 | -0.0048 [-0.0111, +0.0019] | 120 | n.s. |
| final vs zero_shot | en | ECAPA cosine | 0.697 | 0.769 | -0.0716 [-0.0856, -0.0578] | 120 | worse |
| final vs zero_shot | en | UTMOSv2 (predicted MOS) | 2.725 | 2.754 | -0.0294 [-0.1147, +0.0631] | 120 | n.s. |
| final vs zero_shot | en | duration (s) | 5.969 | 5.247 | +0.7221 [+0.5107, +0.9323] | 120 |  |
| final vs zero_shot | hi | WavLM-SV (PS) | 0.953 | 0.958 | -0.0048 [-0.0090, -0.0010] | 120 | worse |
| final vs zero_shot | hi | Whisper CER (PS) | 0.102 | 0.107 | -0.0047 [-0.0250, +0.0163] | 120 | n.s. |
| final vs zero_shot | hi | main-ASR CER | 0.032 | 0.041 | -0.0085 [-0.0138, -0.0031] | 120 | better |
| final vs zero_shot | hi | ECAPA cosine | 0.706 | 0.754 | -0.0471 [-0.0575, -0.0356] | 120 | worse |
| final vs zero_shot | hi | UTMOSv2 (predicted MOS) | 2.621 | 2.579 | +0.0418 [-0.0413, +0.1248] | 120 | n.s. |
| final vs zero_shot | hi | duration (s) | 5.524 | 5.000 | +0.5236 [+0.3607, +0.6927] | 120 |  |
| final vs zero_shot | ta | WavLM-SV (PS) | 0.944 | 0.957 | -0.0125 [-0.0169, -0.0076] | 120 | worse |
| final vs zero_shot | ta | Whisper CER (PS) | 0.141 | 0.131 | +0.0102 [-0.0079, +0.0304] | 120 | n.s. |
| final vs zero_shot | ta | main-ASR CER | 0.065 | 0.057 | +0.0081 [-0.0031, +0.0219] | 120 | n.s. |
| final vs zero_shot | ta | ECAPA cosine | 0.669 | 0.757 | -0.0881 [-0.1033, -0.0717] | 120 | worse |
| final vs zero_shot | ta | UTMOSv2 (predicted MOS) | 2.615 | 2.556 | +0.0596 [-0.0341, +0.1538] | 120 | n.s. |
| final vs zero_shot | ta | duration (s) | 5.520 | 6.011 | -0.4914 [-0.7391, -0.2361] | 120 |  |
| final vs round2_blend_final | bho | WavLM-SV (PS) | 0.954 | 0.960 | -0.0052 [-0.0071, -0.0031] | 360 | worse |
| final vs round2_blend_final | bho | Whisper CER (PS) | 0.209 | 0.203 | +0.0064 [-0.0034, +0.0163] | 360 | n.s. |
| final vs round2_blend_final | bho | main-ASR CER | 0.147 | 0.137 | +0.0109 [+0.0034, +0.0193] | 360 | worse |
| final vs round2_blend_final | bho | Whisper CER vs romanized | 0.212 | 0.206 | +0.0067 [-0.0026, +0.0167] | 360 | n.s. |
| final vs round2_blend_final | bho | ECAPA cosine | 0.716 | 0.766 | -0.0506 [-0.0567, -0.0443] | 360 | worse |
| final vs round2_blend_final | bho | UTMOSv2 (predicted MOS) | 2.595 | 2.618 | -0.0239 [-0.0752, +0.0263] | 360 | n.s. |
| final vs round2_blend_final | bho | duration (s) | 5.817 | 5.430 | +0.3874 [+0.3056, +0.4604] | 360 |  |
| final vs round2_blend_final | en | WavLM-SV (PS) | 0.950 | 0.959 | -0.0093 [-0.0139, -0.0049] | 120 | worse |
| final vs round2_blend_final | en | Whisper CER (PS) | 0.009 | 0.003 | +0.0064 [+0.0011, +0.0139] | 120 | worse |
| final vs round2_blend_final | en | main-ASR CER | 0.009 | 0.003 | +0.0064 [+0.0012, +0.0132] | 120 | worse |
| final vs round2_blend_final | en | ECAPA cosine | 0.697 | 0.767 | -0.0695 [-0.0830, -0.0563] | 120 | worse |
| final vs round2_blend_final | en | UTMOSv2 (predicted MOS) | 2.725 | 2.694 | +0.0311 [-0.0571, +0.1210] | 120 | n.s. |
| final vs round2_blend_final | en | duration (s) | 5.969 | 5.744 | +0.2251 [+0.0371, +0.4212] | 120 |  |
| final vs round2_blend_final | hi | WavLM-SV (PS) | 0.953 | 0.960 | -0.0067 [-0.0109, -0.0027] | 120 | worse |
| final vs round2_blend_final | hi | Whisper CER (PS) | 0.102 | 0.096 | +0.0062 [-0.0148, +0.0279] | 120 | n.s. |
| final vs round2_blend_final | hi | main-ASR CER | 0.032 | 0.033 | -0.0005 [-0.0037, +0.0030] | 120 | n.s. |
| final vs round2_blend_final | hi | ECAPA cosine | 0.706 | 0.767 | -0.0609 [-0.0716, -0.0494] | 120 | worse |
| final vs round2_blend_final | hi | UTMOSv2 (predicted MOS) | 2.621 | 2.627 | -0.0062 [-0.0977, +0.0756] | 120 | n.s. |
| final vs round2_blend_final | hi | duration (s) | 5.524 | 5.639 | -0.1153 [-0.2115, -0.0218] | 120 |  |
| final vs round2_blend_final | ta | WavLM-SV (PS) | 0.944 | 0.956 | -0.0120 [-0.0163, -0.0075] | 120 | worse |
| final vs round2_blend_final | ta | Whisper CER (PS) | 0.141 | 0.136 | +0.0053 [-0.0138, +0.0268] | 120 | n.s. |
| final vs round2_blend_final | ta | main-ASR CER | 0.065 | 0.056 | +0.0085 [+0.0003, +0.0212] | 120 | worse |
| final vs round2_blend_final | ta | ECAPA cosine | 0.669 | 0.741 | -0.0726 [-0.0861, -0.0590] | 120 | worse |
| final vs round2_blend_final | ta | UTMOSv2 (predicted MOS) | 2.615 | 2.597 | +0.0179 [-0.0832, +0.1167] | 120 | n.s. |
| final vs round2_blend_final | ta | duration (s) | 5.520 | 5.470 | +0.0493 [-0.0957, +0.2178] | 120 |  |

## Paired differences per (enrollment, target) pair

| comparison | pair | measure | system | baseline | diff [95 % CI] | n | verdict |
|---|---|---|---|---|---|---|---|
| final vs zero_shot | en>bho | WavLM-SV (PS) | 0.959 | 0.960 | -0.0018 [-0.0049, +0.0015] | 120 | n.s. |
| final vs zero_shot | en>bho | Whisper CER (PS) | 0.207 | 0.189 | +0.0178 [+0.0027, +0.0342] | 120 | worse |
| final vs zero_shot | en>bho | main-ASR CER | 0.150 | 0.146 | +0.0045 [-0.0087, +0.0216] | 120 | n.s. |
| final vs zero_shot | en>bho | Whisper CER vs romanized | 0.210 | 0.193 | +0.0176 [+0.0021, +0.0332] | 120 | worse |
| final vs zero_shot | en>bho | ECAPA cosine | 0.681 | 0.724 | -0.0434 [-0.0539, -0.0333] | 120 | worse |
| final vs zero_shot | en>bho | UTMOSv2 (predicted MOS) | 2.522 | 2.697 | -0.1750 [-0.2444, -0.1092] | 120 | worse |
| final vs zero_shot | en>bho | duration (s) | 5.420 | 5.698 | -0.2782 [-0.3567, -0.1988] | 120 |  |
| final vs zero_shot | en>en | WavLM-SV (PS) | 0.966 | 0.974 | -0.0074 [-0.0131, -0.0019] | 40 | worse |
| final vs zero_shot | en>en | Whisper CER (PS) | 0.003 | 0.010 | -0.0076 [-0.0166, -0.0004] | 40 | better |
| final vs zero_shot | en>en | main-ASR CER | 0.003 | 0.010 | -0.0076 [-0.0165, -0.0006] | 40 | better |
| final vs zero_shot | en>en | ECAPA cosine | 0.708 | 0.768 | -0.0598 [-0.0799, -0.0382] | 40 | worse |
| final vs zero_shot | en>en | UTMOSv2 (predicted MOS) | 2.644 | 2.902 | -0.2577 [-0.3897, -0.1186] | 40 | worse |
| final vs zero_shot | en>en | duration (s) | 5.677 | 5.911 | -0.2340 [-0.4245, -0.0420] | 40 |  |
| final vs zero_shot | en>hi | WavLM-SV (PS) | 0.958 | 0.960 | -0.0019 [-0.0089, +0.0052] | 40 | n.s. |
| final vs zero_shot | en>hi | Whisper CER (PS) | 0.104 | 0.081 | +0.0224 [-0.0098, +0.0535] | 40 | n.s. |
| final vs zero_shot | en>hi | main-ASR CER | 0.035 | 0.036 | -0.0006 [-0.0098, +0.0087] | 40 | n.s. |
| final vs zero_shot | en>hi | ECAPA cosine | 0.651 | 0.719 | -0.0678 [-0.0892, -0.0474] | 40 | worse |
| final vs zero_shot | en>hi | UTMOSv2 (predicted MOS) | 2.489 | 2.664 | -0.1749 [-0.3028, -0.0500] | 40 | worse |
| final vs zero_shot | en>hi | duration (s) | 5.377 | 5.743 | -0.3663 [-0.5622, -0.1840] | 40 |  |
| final vs zero_shot | en>ta | WavLM-SV (PS) | 0.947 | 0.962 | -0.0147 [-0.0245, -0.0067] | 40 | worse |
| final vs zero_shot | en>ta | Whisper CER (PS) | 0.128 | 0.115 | +0.0122 [-0.0111, +0.0342] | 40 | n.s. |
| final vs zero_shot | en>ta | main-ASR CER | 0.053 | 0.051 | +0.0019 [-0.0102, +0.0147] | 40 | n.s. |
| final vs zero_shot | en>ta | ECAPA cosine | 0.613 | 0.737 | -0.1236 [-0.1466, -0.1015] | 40 | worse |
| final vs zero_shot | en>ta | UTMOSv2 (predicted MOS) | 2.448 | 2.676 | -0.2281 [-0.3801, -0.0750] | 40 | worse |
| final vs zero_shot | en>ta | duration (s) | 5.587 | 6.870 | -1.2837 [-1.6315, -0.9632] | 40 |  |
| final vs zero_shot | hi>bho | WavLM-SV (PS) | 0.957 | 0.960 | -0.0028 [-0.0062, +0.0008] | 120 | n.s. |
| final vs zero_shot | hi>bho | Whisper CER (PS) | 0.216 | 0.231 | -0.0150 [-0.0355, +0.0058] | 120 | n.s. |
| final vs zero_shot | hi>bho | main-ASR CER | 0.159 | 0.171 | -0.0124 [-0.0297, +0.0071] | 120 | n.s. |
| final vs zero_shot | hi>bho | Whisper CER vs romanized | 0.219 | 0.234 | -0.0149 [-0.0366, +0.0056] | 120 | n.s. |
| final vs zero_shot | hi>bho | ECAPA cosine | 0.727 | 0.784 | -0.0573 [-0.0706, -0.0439] | 120 | worse |
| final vs zero_shot | hi>bho | UTMOSv2 (predicted MOS) | 2.731 | 2.755 | -0.0244 [-0.0929, +0.0400] | 120 | n.s. |
| final vs zero_shot | hi>bho | duration (s) | 6.730 | 4.910 | +1.8197 [+1.6967, +1.9350] | 120 |  |
| final vs zero_shot | hi>en | WavLM-SV (PS) | 0.955 | 0.966 | -0.0115 [-0.0183, -0.0053] | 40 | worse |
| final vs zero_shot | hi>en | Whisper CER (PS) | 0.013 | 0.018 | -0.0050 [-0.0217, +0.0116] | 40 | n.s. |
| final vs zero_shot | hi>en | main-ASR CER | 0.013 | 0.018 | -0.0050 [-0.0215, +0.0136] | 40 | n.s. |
| final vs zero_shot | hi>en | ECAPA cosine | 0.681 | 0.773 | -0.0920 [-0.1229, -0.0630] | 40 | worse |
| final vs zero_shot | hi>en | UTMOSv2 (predicted MOS) | 2.827 | 2.766 | +0.0612 [-0.0656, +0.1908] | 40 | n.s. |
| final vs zero_shot | hi>en | duration (s) | 6.652 | 5.263 | +1.3898 [+1.0380, +1.7910] | 40 |  |
| final vs zero_shot | hi>hi | WavLM-SV (PS) | 0.958 | 0.962 | -0.0041 [-0.0091, +0.0009] | 40 | n.s. |
| final vs zero_shot | hi>hi | Whisper CER (PS) | 0.101 | 0.122 | -0.0207 [-0.0521, +0.0071] | 40 | n.s. |
| final vs zero_shot | hi>hi | main-ASR CER | 0.030 | 0.043 | -0.0129 [-0.0218, -0.0046] | 40 | better |
| final vs zero_shot | hi>hi | ECAPA cosine | 0.745 | 0.781 | -0.0354 [-0.0545, -0.0169] | 40 | worse |
| final vs zero_shot | hi>hi | UTMOSv2 (predicted MOS) | 2.759 | 2.663 | +0.0956 [-0.0150, +0.2060] | 40 | n.s. |
| final vs zero_shot | hi>hi | duration (s) | 5.755 | 4.940 | +0.8150 [+0.6675, +0.9673] | 40 |  |
| final vs zero_shot | hi>ta | WavLM-SV (PS) | 0.946 | 0.962 | -0.0162 [-0.0248, -0.0084] | 40 | worse |
| final vs zero_shot | hi>ta | Whisper CER (PS) | 0.130 | 0.127 | +0.0029 [-0.0266, +0.0345] | 40 | n.s. |
| final vs zero_shot | hi>ta | main-ASR CER | 0.055 | 0.059 | -0.0036 [-0.0189, +0.0104] | 40 | n.s. |
| final vs zero_shot | hi>ta | ECAPA cosine | 0.667 | 0.753 | -0.0863 [-0.1178, -0.0592] | 40 | worse |
| final vs zero_shot | hi>ta | UTMOSv2 (predicted MOS) | 2.808 | 2.699 | +0.1094 [-0.0240, +0.2401] | 40 | n.s. |
| final vs zero_shot | hi>ta | duration (s) | 5.558 | 5.975 | -0.4170 [-0.7870, -0.0252] | 40 |  |
| final vs zero_shot | ta>bho | WavLM-SV (PS) | 0.948 | 0.950 | -0.0029 [-0.0075, +0.0015] | 120 | n.s. |
| final vs zero_shot | ta>bho | Whisper CER (PS) | 0.204 | 0.245 | -0.0404 [-0.0553, -0.0266] | 120 | better |
| final vs zero_shot | ta>bho | main-ASR CER | 0.133 | 0.171 | -0.0377 [-0.0471, -0.0289] | 120 | better |
| final vs zero_shot | ta>bho | Whisper CER vs romanized | 0.208 | 0.248 | -0.0402 [-0.0533, -0.0267] | 120 | better |
| final vs zero_shot | ta>bho | ECAPA cosine | 0.740 | 0.752 | -0.0120 [-0.0221, -0.0018] | 120 | worse |
| final vs zero_shot | ta>bho | UTMOSv2 (predicted MOS) | 2.531 | 2.419 | +0.1123 [+0.0054, +0.2096] | 120 | better |
| final vs zero_shot | ta>bho | duration (s) | 5.302 | 4.269 | +1.0338 [+0.9693, +1.0938] | 120 |  |
| final vs zero_shot | ta>en | WavLM-SV (PS) | 0.928 | 0.949 | -0.0205 [-0.0286, -0.0125] | 40 | worse |
| final vs zero_shot | ta>en | Whisper CER (PS) | 0.011 | 0.013 | -0.0017 [-0.0081, +0.0051] | 40 | n.s. |
| final vs zero_shot | ta>en | main-ASR CER | 0.011 | 0.013 | -0.0017 [-0.0076, +0.0051] | 40 | n.s. |
| final vs zero_shot | ta>en | ECAPA cosine | 0.702 | 0.765 | -0.0630 [-0.0813, -0.0426] | 40 | worse |
| final vs zero_shot | ta>en | UTMOSv2 (predicted MOS) | 2.703 | 2.595 | +0.1084 [-0.0666, +0.2791] | 40 | n.s. |
| final vs zero_shot | ta>en | duration (s) | 5.577 | 4.566 | +1.0105 [+0.6670, +1.3615] | 40 |  |
| final vs zero_shot | ta>hi | WavLM-SV (PS) | 0.944 | 0.952 | -0.0084 [-0.0164, -0.0006] | 40 | worse |
| final vs zero_shot | ta>hi | Whisper CER (PS) | 0.100 | 0.116 | -0.0158 [-0.0503, +0.0216] | 40 | n.s. |
| final vs zero_shot | ta>hi | main-ASR CER | 0.032 | 0.044 | -0.0120 [-0.0235, -0.0030] | 40 | better |
| final vs zero_shot | ta>hi | ECAPA cosine | 0.723 | 0.761 | -0.0382 [-0.0550, -0.0229] | 40 | worse |
| final vs zero_shot | ta>hi | UTMOSv2 (predicted MOS) | 2.614 | 2.409 | +0.2047 [+0.0399, +0.3775] | 40 | better |
| final vs zero_shot | ta>hi | duration (s) | 5.440 | 4.318 | +1.1220 [+0.8650, +1.4170] | 40 |  |
| final vs zero_shot | ta>ta | WavLM-SV (PS) | 0.940 | 0.947 | -0.0067 [-0.0137, +0.0006] | 40 | n.s. |
| final vs zero_shot | ta>ta | Whisper CER (PS) | 0.167 | 0.151 | +0.0153 [-0.0267, +0.0637] | 40 | n.s. |
| final vs zero_shot | ta>ta | main-ASR CER | 0.086 | 0.060 | +0.0259 [-0.0011, +0.0601] | 40 | n.s. |
| final vs zero_shot | ta>ta | ECAPA cosine | 0.726 | 0.780 | -0.0543 [-0.0755, -0.0302] | 40 | worse |
| final vs zero_shot | ta>ta | UTMOSv2 (predicted MOS) | 2.590 | 2.292 | +0.2976 [+0.1343, +0.4632] | 40 | better |
| final vs zero_shot | ta>ta | duration (s) | 5.415 | 5.188 | +0.2265 [-0.2032, +0.6552] | 40 |  |
| final vs round2_blend_final | en>bho | WavLM-SV (PS) | 0.959 | 0.958 | +0.0007 [-0.0032, +0.0046] | 120 | n.s. |
| final vs round2_blend_final | en>bho | Whisper CER (PS) | 0.207 | 0.186 | +0.0207 [+0.0035, +0.0374] | 120 | worse |
| final vs round2_blend_final | en>bho | main-ASR CER | 0.150 | 0.133 | +0.0174 [+0.0040, +0.0329] | 120 | worse |
| final vs round2_blend_final | en>bho | Whisper CER vs romanized | 0.210 | 0.190 | +0.0205 [+0.0045, +0.0375] | 120 | worse |
| final vs round2_blend_final | en>bho | ECAPA cosine | 0.681 | 0.726 | -0.0457 [-0.0558, -0.0358] | 120 | worse |
| final vs round2_blend_final | en>bho | UTMOSv2 (predicted MOS) | 2.522 | 2.788 | -0.2661 [-0.3398, -0.1951] | 120 | worse |
| final vs round2_blend_final | en>bho | duration (s) | 5.420 | 5.867 | -0.4473 [-0.5079, -0.3891] | 120 |  |
| final vs round2_blend_final | en>en | WavLM-SV (PS) | 0.966 | 0.973 | -0.0064 [-0.0104, -0.0024] | 40 | worse |
| final vs round2_blend_final | en>en | Whisper CER (PS) | 0.003 | 0.003 | -0.0007 [-0.0036, +0.0017] | 40 | n.s. |
| final vs round2_blend_final | en>en | main-ASR CER | 0.003 | 0.003 | -0.0007 [-0.0038, +0.0022] | 40 | n.s. |
| final vs round2_blend_final | en>en | ECAPA cosine | 0.708 | 0.753 | -0.0448 [-0.0623, -0.0257] | 40 | worse |
| final vs round2_blend_final | en>en | UTMOSv2 (predicted MOS) | 2.644 | 2.827 | -0.1830 [-0.3091, -0.0543] | 40 | worse |
| final vs round2_blend_final | en>en | duration (s) | 5.677 | 6.043 | -0.3660 [-0.4443, -0.2890] | 40 |  |
| final vs round2_blend_final | en>hi | WavLM-SV (PS) | 0.958 | 0.959 | -0.0007 [-0.0069, +0.0055] | 40 | n.s. |
| final vs round2_blend_final | en>hi | Whisper CER (PS) | 0.104 | 0.089 | +0.0146 [-0.0157, +0.0479] | 40 | n.s. |
| final vs round2_blend_final | en>hi | main-ASR CER | 0.035 | 0.033 | +0.0021 [-0.0050, +0.0111] | 40 | n.s. |
| final vs round2_blend_final | en>hi | ECAPA cosine | 0.651 | 0.732 | -0.0810 [-0.1017, -0.0622] | 40 | worse |
| final vs round2_blend_final | en>hi | UTMOSv2 (predicted MOS) | 2.489 | 2.808 | -0.3190 [-0.4639, -0.1744] | 40 | worse |
| final vs round2_blend_final | en>hi | duration (s) | 5.377 | 5.837 | -0.4607 [-0.5535, -0.3737] | 40 |  |
| final vs round2_blend_final | en>ta | WavLM-SV (PS) | 0.947 | 0.960 | -0.0132 [-0.0213, -0.0062] | 40 | worse |
| final vs round2_blend_final | en>ta | Whisper CER (PS) | 0.128 | 0.132 | -0.0045 [-0.0391, +0.0263] | 40 | n.s. |
| final vs round2_blend_final | en>ta | main-ASR CER | 0.053 | 0.057 | -0.0039 [-0.0101, +0.0021] | 40 | n.s. |
| final vs round2_blend_final | en>ta | ECAPA cosine | 0.613 | 0.692 | -0.0790 [-0.0992, -0.0588] | 40 | worse |
| final vs round2_blend_final | en>ta | UTMOSv2 (predicted MOS) | 2.448 | 2.737 | -0.2894 [-0.4252, -0.1380] | 40 | worse |
| final vs round2_blend_final | en>ta | duration (s) | 5.587 | 6.113 | -0.5262 [-0.6685, -0.3953] | 40 |  |
| final vs round2_blend_final | hi>bho | WavLM-SV (PS) | 0.957 | 0.964 | -0.0070 [-0.0103, -0.0034] | 120 | worse |
| final vs round2_blend_final | hi>bho | Whisper CER (PS) | 0.216 | 0.207 | +0.0093 [-0.0077, +0.0283] | 120 | n.s. |
| final vs round2_blend_final | hi>bho | main-ASR CER | 0.159 | 0.136 | +0.0229 [+0.0069, +0.0419] | 120 | worse |
| final vs round2_blend_final | hi>bho | Whisper CER vs romanized | 0.219 | 0.208 | +0.0107 [-0.0074, +0.0307] | 120 | n.s. |
| final vs round2_blend_final | hi>bho | ECAPA cosine | 0.727 | 0.802 | -0.0753 [-0.0877, -0.0628] | 120 | worse |
| final vs round2_blend_final | hi>bho | UTMOSv2 (predicted MOS) | 2.731 | 2.635 | +0.0955 [+0.0261, +0.1612] | 120 | better |
| final vs round2_blend_final | hi>bho | duration (s) | 6.730 | 5.715 | +1.0153 [+0.8918, +1.1405] | 120 |  |
| final vs round2_blend_final | hi>en | WavLM-SV (PS) | 0.955 | 0.960 | -0.0055 [-0.0125, +0.0024] | 40 | n.s. |
| final vs round2_blend_final | hi>en | Whisper CER (PS) | 0.013 | 0.001 | +0.0117 [+0.0027, +0.0245] | 40 | worse |
| final vs round2_blend_final | hi>en | main-ASR CER | 0.013 | 0.001 | +0.0117 [+0.0026, +0.0241] | 40 | worse |
| final vs round2_blend_final | hi>en | ECAPA cosine | 0.681 | 0.776 | -0.0947 [-0.1228, -0.0690] | 40 | worse |
| final vs round2_blend_final | hi>en | UTMOSv2 (predicted MOS) | 2.827 | 2.698 | +0.1292 [-0.0015, +0.2665] | 40 | n.s. |
| final vs round2_blend_final | hi>en | duration (s) | 6.652 | 5.900 | +0.7522 [+0.3810, +1.2395] | 40 |  |
| final vs round2_blend_final | hi>hi | WavLM-SV (PS) | 0.958 | 0.965 | -0.0069 [-0.0126, -0.0019] | 40 | worse |
| final vs round2_blend_final | hi>hi | Whisper CER (PS) | 0.101 | 0.093 | +0.0079 [-0.0291, +0.0408] | 40 | n.s. |
| final vs round2_blend_final | hi>hi | main-ASR CER | 0.030 | 0.031 | -0.0013 [-0.0056, +0.0027] | 40 | n.s. |
| final vs round2_blend_final | hi>hi | ECAPA cosine | 0.745 | 0.791 | -0.0452 [-0.0657, -0.0232] | 40 | worse |
| final vs round2_blend_final | hi>hi | UTMOSv2 (predicted MOS) | 2.759 | 2.658 | +0.1015 [-0.0087, +0.2165] | 40 | n.s. |
| final vs round2_blend_final | hi>hi | duration (s) | 5.755 | 5.710 | +0.0460 [-0.0675, +0.1610] | 40 |  |
| final vs round2_blend_final | hi>ta | WavLM-SV (PS) | 0.946 | 0.957 | -0.0118 [-0.0220, -0.0024] | 40 | worse |
| final vs round2_blend_final | hi>ta | Whisper CER (PS) | 0.130 | 0.122 | +0.0077 [-0.0134, +0.0292] | 40 | n.s. |
| final vs round2_blend_final | hi>ta | main-ASR CER | 0.055 | 0.050 | +0.0049 [-0.0021, +0.0133] | 40 | n.s. |
| final vs round2_blend_final | hi>ta | ECAPA cosine | 0.667 | 0.737 | -0.0708 [-0.0993, -0.0464] | 40 | worse |
| final vs round2_blend_final | hi>ta | UTMOSv2 (predicted MOS) | 2.808 | 2.671 | +0.1373 [-0.0110, +0.2643] | 40 | n.s. |
| final vs round2_blend_final | hi>ta | duration (s) | 5.558 | 5.342 | +0.2155 [+0.1142, +0.3347] | 40 |  |
| final vs round2_blend_final | ta>bho | WavLM-SV (PS) | 0.948 | 0.957 | -0.0093 [-0.0130, -0.0058] | 120 | worse |
| final vs round2_blend_final | ta>bho | Whisper CER (PS) | 0.204 | 0.215 | -0.0109 [-0.0253, +0.0050] | 120 | n.s. |
| final vs round2_blend_final | ta>bho | main-ASR CER | 0.133 | 0.141 | -0.0077 [-0.0125, -0.0029] | 120 | better |
| final vs round2_blend_final | ta>bho | Whisper CER vs romanized | 0.208 | 0.219 | -0.0112 [-0.0265, +0.0036] | 120 | n.s. |
| final vs round2_blend_final | ta>bho | ECAPA cosine | 0.740 | 0.770 | -0.0307 [-0.0399, -0.0224] | 120 | worse |
| final vs round2_blend_final | ta>bho | UTMOSv2 (predicted MOS) | 2.531 | 2.432 | +0.0990 [+0.0046, +0.1933] | 120 | better |
| final vs round2_blend_final | ta>bho | duration (s) | 5.302 | 4.708 | +0.5941 [+0.5419, +0.6448] | 120 |  |
| final vs round2_blend_final | ta>en | WavLM-SV (PS) | 0.928 | 0.944 | -0.0160 [-0.0250, -0.0050] | 40 | worse |
| final vs round2_blend_final | ta>en | Whisper CER (PS) | 0.011 | 0.003 | +0.0082 [-0.0019, +0.0255] | 40 | n.s. |
| final vs round2_blend_final | ta>en | main-ASR CER | 0.011 | 0.003 | +0.0082 [-0.0023, +0.0237] | 40 | n.s. |
| final vs round2_blend_final | ta>en | ECAPA cosine | 0.702 | 0.771 | -0.0689 [-0.0867, -0.0498] | 40 | worse |
| final vs round2_blend_final | ta>en | UTMOSv2 (predicted MOS) | 2.703 | 2.556 | +0.1470 [-0.0310, +0.3271] | 40 | n.s. |
| final vs round2_blend_final | ta>en | duration (s) | 5.577 | 5.288 | +0.2890 [+0.0037, +0.5687] | 40 |  |
| final vs round2_blend_final | ta>hi | WavLM-SV (PS) | 0.944 | 0.956 | -0.0125 [-0.0207, -0.0040] | 40 | worse |
| final vs round2_blend_final | ta>hi | Whisper CER (PS) | 0.100 | 0.104 | -0.0038 [-0.0408, +0.0339] | 40 | n.s. |
| final vs round2_blend_final | ta>hi | main-ASR CER | 0.032 | 0.035 | -0.0023 [-0.0070, +0.0017] | 40 | n.s. |
| final vs round2_blend_final | ta>hi | ECAPA cosine | 0.723 | 0.779 | -0.0563 [-0.0706, -0.0435] | 40 | worse |
| final vs round2_blend_final | ta>hi | UTMOSv2 (predicted MOS) | 2.614 | 2.415 | +0.1990 [+0.0670, +0.3356] | 40 | better |
| final vs round2_blend_final | ta>hi | duration (s) | 5.440 | 5.371 | +0.0690 [-0.1420, +0.2770] | 40 |  |
| final vs round2_blend_final | ta>ta | WavLM-SV (PS) | 0.940 | 0.951 | -0.0109 [-0.0169, -0.0051] | 40 | worse |
| final vs round2_blend_final | ta>ta | Whisper CER (PS) | 0.167 | 0.154 | +0.0127 [-0.0295, +0.0593] | 40 | n.s. |
| final vs round2_blend_final | ta>ta | main-ASR CER | 0.086 | 0.061 | +0.0245 [+0.0022, +0.0556] | 40 | worse |
| final vs round2_blend_final | ta>ta | ECAPA cosine | 0.726 | 0.794 | -0.0678 [-0.0912, -0.0456] | 40 | worse |
| final vs round2_blend_final | ta>ta | UTMOSv2 (predicted MOS) | 2.590 | 2.384 | +0.2057 [+0.0325, +0.3874] | 40 | better |
| final vs round2_blend_final | ta>ta | duration (s) | 5.415 | 4.956 | +0.4588 [+0.1300, +0.8362] | 40 |  |
