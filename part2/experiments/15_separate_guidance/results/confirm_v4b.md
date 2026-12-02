# Confirmation of the inference pilot winners on the main evaluation set (v4b, 720 items)

Paired PS bootstrap (Appendix A, 1000 replicates, 95% CI). Hindi / Tamil: Part 4 metrics (judging metrics); Bhojpuri / English: PS metrics. All predicted metrics; no listening test was run. 'better'/'worse' = the CI excludes 0 in that direction (CER: lower is better).

## Headline (means)

| system | P4 naturalness (hi+ta) | P4 speaker sim (hi+ta) | P4 pronunciation (hi+ta) | Bhojpuri WavLM-SV | Bhojpuri Whisper CER | Bhojpuri main-ASR CER | English WavLM-SV | English Whisper CER | WavLM-SV (4 langs) | Whisper CER (4 langs) | n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| zero-shot cascade (untrained OmniVoice, untrained Seed-VC) | 3.975 | 6.821 | 0.366 | 0.957 | 0.222 | 0.163 | 0.963 | 0.014 | 0.959 | 0.118 | 720 |
| proposed system (trained Seed-VC + trained OmniVoice, blend 0.5) | 3.994 | 6.050 | 0.401 | 0.955 | 0.198 | 0.136 | 0.954 | 0.001 | 0.952 | 0.109 | 720 |
| codebook-independent OmniVoice (current bank, blend 0.5) | 3.997 | 6.166 | 0.388 | 0.955 | 0.200 | 0.139 | 0.957 | 0.002 | 0.953 | 0.108 | 720 |
| proposed system + adapter blend-back 0.75 | 3.967 | 6.480 | 0.388 | 0.956 | 0.201 | 0.134 | 0.955 | 0.002 | 0.955 | 0.108 | 720 |
| codebook-independent + adapter blend-back 0.75 | 3.964 | 6.480 | 0.394 | 0.957 | 0.198 | 0.135 | 0.956 | 0.002 | 0.955 | 0.107 | 720 |
| proposed system + blend-back 0.75 + separate guidance (voice 3, donor 0.5) | 3.992 | 6.886 | 0.371 | 0.958 | 0.210 | 0.139 | 0.959 | 0.004 | 0.957 | 0.113 | 720 |
| codebook-independent + blend-back 0.75 + separate guidance (voice 3, donor 0.5) | 3.994 | 6.829 | 0.370 | 0.959 | 0.212 | 0.140 | 0.962 | 0.011 | 0.959 | 0.119 | 720 |
| GOP-loss OmniVoice (trained Seed-VC, blend 0.5) | 3.993 | 6.014 | 0.417 | 0.953 | 0.197 | 0.132 | 0.953 | 0.001 | 0.951 | 0.107 | 720 |
| GOP-loss OmniVoice + adapter blend-back 0.75 | 3.971 | 6.449 | 0.408 | 0.956 | 0.191 | 0.135 | 0.952 | 0.002 | 0.954 | 0.107 | 720 |
| GOP-loss + blend-back 0.75 + separate guidance (voice 3, donor 0.5) | 3.994 | 6.858 | 0.379 | 0.960 | 0.203 | 0.137 | 0.959 | 0.003 | 0.959 | 0.109 | 720 |

## GOP-loss OmniVoice (trained Seed-VC, blend 0.5)

vs proposed system (trained Seed-VC + trained OmniVoice, blend 0.5):

| language | measure | candidate | reference | diff [95% CI] | n | verdict |
|---|---|---|---|---|---|---|
| hi | Part 4 naturalness | 4.073 | 4.089 | -0.016 [-0.038, +0.007] | 120 | n.s. |
| hi | Part 4 speaker similarity | 6.330 | 6.240 | +0.090 [-0.031, +0.203] | 120 | n.s. |
| hi | Part 4 pronunciation | 0.453 | 0.441 | +0.012 [-0.009, +0.035] | 120 | n.s. |
| hi | WavLM-SV | 0.954 | 0.952 | +0.001 [-0.002, +0.005] | 120 | n.s. |
| hi | Whisper CER | 0.086 | 0.088 | -0.002 [-0.018, +0.011] | 120 | n.s. |
| ta | Part 4 naturalness | 3.914 | 3.898 | +0.016 [-0.007, +0.038] | 120 | n.s. |
| ta | Part 4 speaker similarity | 5.698 | 5.861 | -0.163 [-0.335, -0.002] | 120 | worse |
| ta | Part 4 pronunciation | 0.382 | 0.361 | +0.021 [-0.021, +0.069] | 120 | n.s. |
| ta | WavLM-SV | 0.945 | 0.945 | +0.000 [-0.005, +0.005] | 120 | n.s. |
| ta | Whisper CER | 0.143 | 0.148 | -0.005 [-0.018, +0.009] | 120 | n.s. |
| bho | WavLM-SV | 0.953 | 0.955 | -0.002 [-0.004, -0.000] | 360 | worse |
| bho | Whisper CER | 0.197 | 0.198 | -0.001 [-0.012, +0.014] | 360 | n.s. |
| bho | main-ASR CER | 0.132 | 0.136 | -0.004 [-0.007, -0.001] | 360 | better |
| en | WavLM-SV | 0.953 | 0.954 | -0.001 [-0.004, +0.003] | 120 | n.s. |
| en | Whisper CER | 0.001 | 0.001 | +0.000 [+0.000, +0.000] | 120 | n.s. |

vs codebook-independent OmniVoice (current bank, blend 0.5):

| language | measure | candidate | reference | diff [95% CI] | n | verdict |
|---|---|---|---|---|---|---|
| hi | Part 4 naturalness | 4.073 | 4.089 | -0.016 [-0.041, +0.008] | 120 | n.s. |
| hi | Part 4 speaker similarity | 6.330 | 6.454 | -0.124 [-0.264, +0.001] | 120 | n.s. |
| hi | Part 4 pronunciation | 0.453 | 0.444 | +0.009 [-0.011, +0.029] | 120 | n.s. |
| hi | WavLM-SV | 0.954 | 0.954 | -0.000 [-0.004, +0.004] | 120 | n.s. |
| hi | Whisper CER | 0.086 | 0.093 | -0.007 [-0.023, +0.009] | 120 | n.s. |
| ta | Part 4 naturalness | 3.914 | 3.905 | +0.008 [-0.015, +0.031] | 120 | n.s. |
| ta | Part 4 speaker similarity | 5.698 | 5.877 | -0.179 [-0.372, +0.014] | 120 | n.s. |
| ta | Part 4 pronunciation | 0.382 | 0.332 | +0.050 [+0.006, +0.094] | 120 | better |
| ta | WavLM-SV | 0.945 | 0.946 | -0.001 [-0.005, +0.003] | 120 | n.s. |
| ta | Whisper CER | 0.143 | 0.138 | +0.005 [-0.008, +0.019] | 120 | n.s. |
| bho | WavLM-SV | 0.953 | 0.955 | -0.002 [-0.004, -0.000] | 360 | worse |
| bho | Whisper CER | 0.197 | 0.200 | -0.003 [-0.014, +0.012] | 360 | n.s. |
| bho | main-ASR CER | 0.132 | 0.139 | -0.007 [-0.010, -0.004] | 360 | better |
| en | WavLM-SV | 0.953 | 0.957 | -0.004 [-0.008, -0.000] | 120 | worse |
| en | Whisper CER | 0.001 | 0.002 | -0.001 [-0.002, +0.000] | 120 | n.s. |


## GOP-loss OmniVoice + adapter blend-back 0.75

vs GOP-loss OmniVoice (trained Seed-VC, blend 0.5):

| language | measure | candidate | reference | diff [95% CI] | n | verdict |
|---|---|---|---|---|---|---|
| hi | Part 4 naturalness | 4.061 | 4.073 | -0.012 [-0.040, +0.016] | 120 | n.s. |
| hi | Part 4 speaker similarity | 6.727 | 6.330 | +0.397 [+0.217, +0.595] | 120 | better |
| hi | Part 4 pronunciation | 0.419 | 0.453 | -0.034 [-0.067, -0.006] | 120 | worse |
| hi | WavLM-SV | 0.957 | 0.954 | +0.003 [+0.000, +0.007] | 120 | better |
| hi | Whisper CER | 0.100 | 0.086 | +0.013 [+0.001, +0.026] | 120 | worse |
| ta | Part 4 naturalness | 3.881 | 3.914 | -0.033 [-0.058, -0.008] | 120 | worse |
| ta | Part 4 speaker similarity | 6.170 | 5.698 | +0.472 [+0.326, +0.645] | 120 | better |
| ta | Part 4 pronunciation | 0.396 | 0.382 | +0.015 [-0.028, +0.056] | 120 | n.s. |
| ta | WavLM-SV | 0.950 | 0.945 | +0.005 [+0.001, +0.009] | 120 | better |
| ta | Whisper CER | 0.134 | 0.143 | -0.009 [-0.024, +0.006] | 120 | n.s. |
| bho | WavLM-SV | 0.956 | 0.953 | +0.003 [+0.001, +0.005] | 360 | better |
| bho | Whisper CER | 0.191 | 0.197 | -0.006 [-0.021, +0.005] | 360 | n.s. |
| bho | main-ASR CER | 0.135 | 0.132 | +0.002 [-0.001, +0.005] | 360 | n.s. |
| en | WavLM-SV | 0.952 | 0.953 | -0.001 [-0.004, +0.002] | 120 | n.s. |
| en | Whisper CER | 0.002 | 0.001 | +0.000 [-0.000, +0.001] | 120 | n.s. |

vs proposed system + adapter blend-back 0.75:

| language | measure | candidate | reference | diff [95% CI] | n | verdict |
|---|---|---|---|---|---|---|
| hi | Part 4 naturalness | 4.061 | 4.067 | -0.006 [-0.029, +0.019] | 120 | n.s. |
| hi | Part 4 speaker similarity | 6.727 | 6.703 | +0.023 [-0.082, +0.116] | 120 | n.s. |
| hi | Part 4 pronunciation | 0.419 | 0.409 | +0.010 [-0.017, +0.036] | 120 | n.s. |
| hi | WavLM-SV | 0.957 | 0.957 | +0.000 [-0.003, +0.004] | 120 | n.s. |
| hi | Whisper CER | 0.100 | 0.083 | +0.016 [+0.003, +0.030] | 120 | worse |
| ta | Part 4 naturalness | 3.881 | 3.867 | +0.014 [-0.008, +0.035] | 120 | n.s. |
| ta | Part 4 speaker similarity | 6.170 | 6.257 | -0.087 [-0.178, +0.011] | 120 | n.s. |
| ta | Part 4 pronunciation | 0.396 | 0.367 | +0.029 [-0.017, +0.071] | 120 | n.s. |
| ta | WavLM-SV | 0.950 | 0.951 | -0.001 [-0.004, +0.002] | 120 | n.s. |
| ta | Whisper CER | 0.134 | 0.146 | -0.012 [-0.024, -0.000] | 120 | better |
| bho | WavLM-SV | 0.956 | 0.956 | -0.000 [-0.002, +0.001] | 360 | n.s. |
| bho | Whisper CER | 0.191 | 0.201 | -0.010 [-0.018, -0.002] | 360 | better |
| bho | main-ASR CER | 0.135 | 0.134 | +0.000 [-0.002, +0.003] | 360 | n.s. |
| en | WavLM-SV | 0.952 | 0.955 | -0.003 [-0.006, +0.001] | 120 | n.s. |
| en | Whisper CER | 0.002 | 0.002 | -0.000 [-0.001, +0.001] | 120 | n.s. |

vs codebook-independent + adapter blend-back 0.75:

| language | measure | candidate | reference | diff [95% CI] | n | verdict |
|---|---|---|---|---|---|---|
| hi | Part 4 naturalness | 4.061 | 4.063 | -0.002 [-0.027, +0.023] | 120 | n.s. |
| hi | Part 4 speaker similarity | 6.727 | 6.736 | -0.009 [-0.095, +0.069] | 120 | n.s. |
| hi | Part 4 pronunciation | 0.419 | 0.407 | +0.012 [-0.015, +0.037] | 120 | n.s. |
| hi | WavLM-SV | 0.957 | 0.957 | +0.001 [-0.002, +0.004] | 120 | n.s. |
| hi | Whisper CER | 0.100 | 0.085 | +0.015 [-0.000, +0.030] | 120 | n.s. |
| ta | Part 4 naturalness | 3.881 | 3.865 | +0.016 [-0.008, +0.037] | 120 | n.s. |
| ta | Part 4 speaker similarity | 6.170 | 6.224 | -0.054 [-0.156, +0.048] | 120 | n.s. |
| ta | Part 4 pronunciation | 0.396 | 0.381 | +0.016 [-0.029, +0.061] | 120 | n.s. |
| ta | WavLM-SV | 0.950 | 0.951 | -0.001 [-0.004, +0.002] | 120 | n.s. |
| ta | Whisper CER | 0.134 | 0.145 | -0.010 [-0.024, +0.003] | 120 | n.s. |
| bho | WavLM-SV | 0.956 | 0.957 | -0.001 [-0.002, +0.001] | 360 | n.s. |
| bho | Whisper CER | 0.191 | 0.198 | -0.007 [-0.014, -0.001] | 360 | better |
| bho | main-ASR CER | 0.135 | 0.135 | -0.000 [-0.003, +0.003] | 360 | n.s. |
| en | WavLM-SV | 0.952 | 0.956 | -0.004 [-0.006, -0.001] | 120 | worse |
| en | Whisper CER | 0.002 | 0.002 | +0.000 [-0.001, +0.001] | 120 | n.s. |

vs zero-shot cascade (untrained OmniVoice, untrained Seed-VC):

| language | measure | candidate | reference | diff [95% CI] | n | verdict |
|---|---|---|---|---|---|---|
| hi | Part 4 naturalness | 4.061 | 4.082 | -0.020 [-0.058, +0.013] | 120 | n.s. |
| hi | Part 4 speaker similarity | 6.727 | 6.921 | -0.194 [-0.338, -0.054] | 120 | worse |
| hi | Part 4 pronunciation | 0.419 | 0.396 | +0.023 [-0.012, +0.057] | 120 | n.s. |
| hi | WavLM-SV | 0.957 | 0.958 | -0.001 [-0.004, +0.003] | 120 | n.s. |
| hi | Whisper CER | 0.100 | 0.107 | -0.007 [-0.029, +0.013] | 120 | n.s. |
| ta | Part 4 naturalness | 3.881 | 3.869 | +0.011 [-0.023, +0.048] | 120 | n.s. |
| ta | Part 4 speaker similarity | 6.170 | 6.721 | -0.550 [-0.705, -0.405] | 120 | worse |
| ta | Part 4 pronunciation | 0.396 | 0.335 | +0.061 [-0.000, +0.116] | 120 | n.s. |
| ta | WavLM-SV | 0.950 | 0.957 | -0.007 [-0.011, -0.003] | 120 | worse |
| ta | Whisper CER | 0.134 | 0.131 | +0.003 [-0.013, +0.021] | 120 | n.s. |
| bho | WavLM-SV | 0.956 | 0.957 | -0.001 [-0.003, +0.001] | 360 | n.s. |
| bho | Whisper CER | 0.191 | 0.222 | -0.030 [-0.038, -0.023] | 360 | better |
| bho | main-ASR CER | 0.135 | 0.163 | -0.028 [-0.033, -0.023] | 360 | better |
| en | WavLM-SV | 0.952 | 0.963 | -0.011 [-0.014, -0.008] | 120 | worse |
| en | Whisper CER | 0.002 | 0.014 | -0.012 [-0.020, -0.006] | 120 | better |


## GOP-loss + blend-back 0.75 + separate guidance (voice 3, donor 0.5)

vs GOP-loss OmniVoice + adapter blend-back 0.75:

| language | measure | candidate | reference | diff [95% CI] | n | verdict |
|---|---|---|---|---|---|---|
| hi | Part 4 naturalness | 4.101 | 4.061 | +0.040 [+0.012, +0.065] | 120 | better |
| hi | Part 4 speaker similarity | 7.113 | 6.727 | +0.386 [+0.282, +0.496] | 120 | better |
| hi | Part 4 pronunciation | 0.418 | 0.419 | -0.001 [-0.019, +0.016] | 120 | n.s. |
| hi | WavLM-SV | 0.960 | 0.957 | +0.003 [-0.000, +0.005] | 120 | n.s. |
| hi | Whisper CER | 0.096 | 0.100 | -0.004 [-0.018, +0.011] | 120 | n.s. |
| ta | Part 4 naturalness | 3.887 | 3.881 | +0.007 [-0.017, +0.033] | 120 | n.s. |
| ta | Part 4 speaker similarity | 6.604 | 6.170 | +0.433 [+0.306, +0.554] | 120 | better |
| ta | Part 4 pronunciation | 0.339 | 0.396 | -0.057 [-0.103, -0.011] | 120 | worse |
| ta | WavLM-SV | 0.956 | 0.950 | +0.006 [+0.003, +0.010] | 120 | better |
| ta | Whisper CER | 0.136 | 0.134 | +0.002 [-0.013, +0.015] | 120 | n.s. |
| bho | WavLM-SV | 0.960 | 0.956 | +0.004 [+0.002, +0.006] | 360 | better |
| bho | Whisper CER | 0.203 | 0.191 | +0.011 [+0.005, +0.018] | 360 | worse |
| bho | main-ASR CER | 0.137 | 0.135 | +0.002 [-0.001, +0.005] | 360 | n.s. |
| en | WavLM-SV | 0.959 | 0.952 | +0.007 [+0.004, +0.010] | 120 | better |
| en | Whisper CER | 0.003 | 0.002 | +0.001 [-0.000, +0.002] | 120 | n.s. |

vs GOP-loss OmniVoice (trained Seed-VC, blend 0.5):

| language | measure | candidate | reference | diff [95% CI] | n | verdict |
|---|---|---|---|---|---|---|
| hi | Part 4 naturalness | 4.101 | 4.073 | +0.028 [-0.003, +0.058] | 120 | n.s. |
| hi | Part 4 speaker similarity | 7.113 | 6.330 | +0.783 [+0.616, +0.955] | 120 | better |
| hi | Part 4 pronunciation | 0.418 | 0.453 | -0.035 [-0.067, -0.007] | 120 | worse |
| hi | WavLM-SV | 0.960 | 0.954 | +0.006 [+0.002, +0.009] | 120 | better |
| hi | Whisper CER | 0.096 | 0.086 | +0.010 [-0.002, +0.021] | 120 | n.s. |
| ta | Part 4 naturalness | 3.887 | 3.914 | -0.026 [-0.054, +0.005] | 120 | n.s. |
| ta | Part 4 speaker similarity | 6.604 | 5.698 | +0.906 [+0.711, +1.101] | 120 | better |
| ta | Part 4 pronunciation | 0.339 | 0.382 | -0.042 [-0.097, +0.010] | 120 | n.s. |
| ta | WavLM-SV | 0.956 | 0.945 | +0.011 [+0.006, +0.015] | 120 | better |
| ta | Whisper CER | 0.136 | 0.143 | -0.007 [-0.025, +0.008] | 120 | n.s. |
| bho | WavLM-SV | 0.960 | 0.953 | +0.007 [+0.005, +0.009] | 360 | better |
| bho | Whisper CER | 0.203 | 0.197 | +0.006 [-0.010, +0.016] | 360 | n.s. |
| bho | main-ASR CER | 0.137 | 0.132 | +0.004 [+0.001, +0.007] | 360 | worse |
| en | WavLM-SV | 0.959 | 0.953 | +0.006 [+0.002, +0.010] | 120 | better |
| en | Whisper CER | 0.003 | 0.001 | +0.001 [+0.000, +0.002] | 120 | worse |

vs zero-shot cascade (untrained OmniVoice, untrained Seed-VC):

| language | measure | candidate | reference | diff [95% CI] | n | verdict |
|---|---|---|---|---|---|---|
| hi | Part 4 naturalness | 4.101 | 4.082 | +0.020 [-0.013, +0.051] | 120 | n.s. |
| hi | Part 4 speaker similarity | 7.113 | 6.921 | +0.192 [+0.086, +0.290] | 120 | better |
| hi | Part 4 pronunciation | 0.418 | 0.396 | +0.022 [-0.008, +0.052] | 120 | n.s. |
| hi | WavLM-SV | 0.960 | 0.958 | +0.002 [-0.001, +0.005] | 120 | n.s. |
| hi | Whisper CER | 0.096 | 0.107 | -0.011 [-0.031, +0.007] | 120 | n.s. |
| ta | Part 4 naturalness | 3.887 | 3.869 | +0.018 [-0.015, +0.057] | 120 | n.s. |
| ta | Part 4 speaker similarity | 6.604 | 6.721 | -0.117 [-0.251, +0.014] | 120 | n.s. |
| ta | Part 4 pronunciation | 0.339 | 0.335 | +0.004 [-0.052, +0.060] | 120 | n.s. |
| ta | WavLM-SV | 0.956 | 0.957 | -0.001 [-0.004, +0.003] | 120 | n.s. |
| ta | Whisper CER | 0.136 | 0.131 | +0.005 [-0.012, +0.020] | 120 | n.s. |
| bho | WavLM-SV | 0.960 | 0.957 | +0.003 [+0.001, +0.005] | 360 | better |
| bho | Whisper CER | 0.203 | 0.222 | -0.019 [-0.027, -0.011] | 360 | better |
| bho | main-ASR CER | 0.137 | 0.163 | -0.026 [-0.031, -0.021] | 360 | better |
| en | WavLM-SV | 0.959 | 0.963 | -0.004 [-0.007, -0.001] | 120 | worse |
| en | Whisper CER | 0.003 | 0.014 | -0.011 [-0.019, -0.005] | 120 | better |


## proposed system + adapter blend-back 0.75

vs proposed system (trained Seed-VC + trained OmniVoice, blend 0.5):

| language | measure | candidate | reference | diff [95% CI] | n | verdict |
|---|---|---|---|---|---|---|
| hi | Part 4 naturalness | 4.067 | 4.089 | -0.022 [-0.052, +0.006] | 120 | n.s. |
| hi | Part 4 speaker similarity | 6.703 | 6.240 | +0.464 [+0.283, +0.638] | 120 | better |
| hi | Part 4 pronunciation | 0.409 | 0.441 | -0.032 [-0.067, +0.001] | 120 | n.s. |
| hi | WavLM-SV | 0.957 | 0.952 | +0.005 [+0.001, +0.008] | 120 | better |
| hi | Whisper CER | 0.083 | 0.088 | -0.005 [-0.018, +0.007] | 120 | n.s. |
| ta | Part 4 naturalness | 3.867 | 3.898 | -0.031 [-0.056, -0.008] | 120 | worse |
| ta | Part 4 speaker similarity | 6.257 | 5.861 | +0.397 [+0.254, +0.535] | 120 | better |
| ta | Part 4 pronunciation | 0.367 | 0.361 | +0.007 [-0.038, +0.055] | 120 | n.s. |
| ta | WavLM-SV | 0.951 | 0.945 | +0.006 [+0.002, +0.010] | 120 | better |
| ta | Whisper CER | 0.146 | 0.148 | -0.002 [-0.017, +0.013] | 120 | n.s. |
| bho | WavLM-SV | 0.956 | 0.955 | +0.001 [-0.000, +0.003] | 360 | n.s. |
| bho | Whisper CER | 0.201 | 0.198 | +0.003 [-0.005, +0.012] | 360 | n.s. |
| bho | main-ASR CER | 0.134 | 0.136 | -0.002 [-0.005, +0.001] | 360 | n.s. |
| en | WavLM-SV | 0.955 | 0.954 | +0.001 [-0.002, +0.004] | 120 | n.s. |
| en | Whisper CER | 0.002 | 0.001 | +0.000 [+0.000, +0.001] | 120 | n.s. |

vs zero-shot cascade (untrained OmniVoice, untrained Seed-VC):

| language | measure | candidate | reference | diff [95% CI] | n | verdict |
|---|---|---|---|---|---|---|
| hi | Part 4 naturalness | 4.067 | 4.082 | -0.015 [-0.052, +0.020] | 120 | n.s. |
| hi | Part 4 speaker similarity | 6.703 | 6.921 | -0.217 [-0.353, -0.074] | 120 | worse |
| hi | Part 4 pronunciation | 0.409 | 0.396 | +0.013 [-0.026, +0.051] | 120 | n.s. |
| hi | WavLM-SV | 0.957 | 0.958 | -0.001 [-0.005, +0.003] | 120 | n.s. |
| hi | Whisper CER | 0.083 | 0.107 | -0.023 [-0.041, -0.007] | 120 | better |
| ta | Part 4 naturalness | 3.867 | 3.869 | -0.003 [-0.035, +0.032] | 120 | n.s. |
| ta | Part 4 speaker similarity | 6.257 | 6.721 | -0.463 [-0.633, -0.302] | 120 | worse |
| ta | Part 4 pronunciation | 0.367 | 0.335 | +0.032 [-0.026, +0.090] | 120 | n.s. |
| ta | WavLM-SV | 0.951 | 0.957 | -0.006 [-0.010, -0.002] | 120 | worse |
| ta | Whisper CER | 0.146 | 0.131 | +0.015 [-0.003, +0.034] | 120 | n.s. |
| bho | WavLM-SV | 0.956 | 0.957 | -0.001 [-0.003, +0.001] | 360 | n.s. |
| bho | Whisper CER | 0.201 | 0.222 | -0.021 [-0.030, -0.011] | 360 | better |
| bho | main-ASR CER | 0.134 | 0.163 | -0.028 [-0.033, -0.024] | 360 | better |
| en | WavLM-SV | 0.955 | 0.963 | -0.008 [-0.012, -0.005] | 120 | worse |
| en | Whisper CER | 0.002 | 0.014 | -0.012 [-0.020, -0.006] | 120 | better |


## codebook-independent + adapter blend-back 0.75

vs codebook-independent OmniVoice (current bank, blend 0.5):

| language | measure | candidate | reference | diff [95% CI] | n | verdict |
|---|---|---|---|---|---|---|
| hi | Part 4 naturalness | 4.063 | 4.089 | -0.026 [-0.052, +0.001] | 120 | n.s. |
| hi | Part 4 speaker similarity | 6.736 | 6.454 | +0.282 [+0.124, +0.449] | 120 | better |
| hi | Part 4 pronunciation | 0.407 | 0.444 | -0.037 [-0.064, -0.014] | 120 | worse |
| hi | WavLM-SV | 0.957 | 0.954 | +0.003 [-0.001, +0.008] | 120 | n.s. |
| hi | Whisper CER | 0.085 | 0.093 | -0.008 [-0.023, +0.007] | 120 | n.s. |
| ta | Part 4 naturalness | 3.865 | 3.905 | -0.040 [-0.068, -0.014] | 120 | worse |
| ta | Part 4 speaker similarity | 6.224 | 5.877 | +0.347 [+0.180, +0.514] | 120 | better |
| ta | Part 4 pronunciation | 0.381 | 0.332 | +0.049 [-0.002, +0.096] | 120 | n.s. |
| ta | WavLM-SV | 0.951 | 0.946 | +0.005 [+0.001, +0.009] | 120 | better |
| ta | Whisper CER | 0.145 | 0.138 | +0.007 [-0.010, +0.024] | 120 | n.s. |
| bho | WavLM-SV | 0.957 | 0.955 | +0.002 [+0.000, +0.004] | 360 | better |
| bho | Whisper CER | 0.198 | 0.200 | -0.002 [-0.010, +0.005] | 360 | n.s. |
| bho | main-ASR CER | 0.135 | 0.139 | -0.005 [-0.008, -0.001] | 360 | better |
| en | WavLM-SV | 0.956 | 0.957 | -0.002 [-0.004, +0.001] | 120 | n.s. |
| en | Whisper CER | 0.002 | 0.002 | -0.001 [-0.002, +0.001] | 120 | n.s. |

vs proposed system (trained Seed-VC + trained OmniVoice, blend 0.5):

| language | measure | candidate | reference | diff [95% CI] | n | verdict |
|---|---|---|---|---|---|---|
| hi | Part 4 naturalness | 4.063 | 4.089 | -0.026 [-0.057, +0.005] | 120 | n.s. |
| hi | Part 4 speaker similarity | 6.736 | 6.240 | +0.496 [+0.321, +0.669] | 120 | better |
| hi | Part 4 pronunciation | 0.407 | 0.441 | -0.034 [-0.067, -0.001] | 120 | worse |
| hi | WavLM-SV | 0.957 | 0.952 | +0.004 [+0.001, +0.008] | 120 | better |
| hi | Whisper CER | 0.085 | 0.088 | -0.003 [-0.017, +0.009] | 120 | n.s. |
| ta | Part 4 naturalness | 3.865 | 3.898 | -0.033 [-0.057, -0.009] | 120 | worse |
| ta | Part 4 speaker similarity | 6.224 | 5.861 | +0.363 [+0.218, +0.520] | 120 | better |
| ta | Part 4 pronunciation | 0.381 | 0.361 | +0.020 [-0.016, +0.060] | 120 | n.s. |
| ta | WavLM-SV | 0.951 | 0.945 | +0.006 [+0.002, +0.009] | 120 | better |
| ta | Whisper CER | 0.145 | 0.148 | -0.003 [-0.018, +0.012] | 120 | n.s. |
| bho | WavLM-SV | 0.957 | 0.955 | +0.002 [+0.000, +0.004] | 360 | better |
| bho | Whisper CER | 0.198 | 0.198 | +0.000 [-0.007, +0.008] | 360 | n.s. |
| bho | main-ASR CER | 0.135 | 0.136 | -0.002 [-0.005, +0.001] | 360 | n.s. |
| en | WavLM-SV | 0.956 | 0.954 | +0.002 [-0.001, +0.005] | 120 | n.s. |
| en | Whisper CER | 0.002 | 0.001 | +0.000 [+0.000, +0.001] | 120 | n.s. |

vs zero-shot cascade (untrained OmniVoice, untrained Seed-VC):

| language | measure | candidate | reference | diff [95% CI] | n | verdict |
|---|---|---|---|---|---|---|
| hi | Part 4 naturalness | 4.063 | 4.082 | -0.018 [-0.054, +0.016] | 120 | n.s. |
| hi | Part 4 speaker similarity | 6.736 | 6.921 | -0.185 [-0.309, -0.045] | 120 | worse |
| hi | Part 4 pronunciation | 0.407 | 0.396 | +0.011 [-0.024, +0.044] | 120 | n.s. |
| hi | WavLM-SV | 0.957 | 0.958 | -0.001 [-0.005, +0.002] | 120 | n.s. |
| hi | Whisper CER | 0.085 | 0.107 | -0.022 [-0.037, -0.007] | 120 | better |
| ta | Part 4 naturalness | 3.865 | 3.869 | -0.004 [-0.035, +0.029] | 120 | n.s. |
| ta | Part 4 speaker similarity | 6.224 | 6.721 | -0.497 [-0.653, -0.363] | 120 | worse |
| ta | Part 4 pronunciation | 0.381 | 0.335 | +0.046 [-0.011, +0.099] | 120 | n.s. |
| ta | WavLM-SV | 0.951 | 0.957 | -0.006 [-0.010, -0.002] | 120 | worse |
| ta | Whisper CER | 0.145 | 0.131 | +0.014 [-0.005, +0.031] | 120 | n.s. |
| bho | WavLM-SV | 0.957 | 0.957 | -0.000 [-0.002, +0.002] | 360 | n.s. |
| bho | Whisper CER | 0.198 | 0.222 | -0.023 [-0.032, -0.014] | 360 | better |
| bho | main-ASR CER | 0.135 | 0.163 | -0.028 [-0.033, -0.023] | 360 | better |
| en | WavLM-SV | 0.956 | 0.963 | -0.007 [-0.010, -0.004] | 120 | worse |
| en | Whisper CER | 0.002 | 0.014 | -0.012 [-0.020, -0.006] | 120 | better |


## proposed system + blend-back 0.75 + separate guidance (voice 3, donor 0.5)

vs proposed system + adapter blend-back 0.75:

| language | measure | candidate | reference | diff [95% CI] | n | verdict |
|---|---|---|---|---|---|---|
| hi | Part 4 naturalness | 4.096 | 4.067 | +0.029 [+0.002, +0.058] | 120 | better |
| hi | Part 4 speaker similarity | 7.194 | 6.703 | +0.491 [+0.400, +0.587] | 120 | better |
| hi | Part 4 pronunciation | 0.415 | 0.409 | +0.006 [-0.017, +0.028] | 120 | n.s. |
| hi | WavLM-SV | 0.960 | 0.957 | +0.003 [-0.001, +0.006] | 120 | n.s. |
| hi | Whisper CER | 0.091 | 0.083 | +0.008 [-0.005, +0.023] | 120 | n.s. |
| ta | Part 4 naturalness | 3.888 | 3.867 | +0.022 [+0.001, +0.045] | 120 | better |
| ta | Part 4 speaker similarity | 6.577 | 6.257 | +0.320 [+0.189, +0.466] | 120 | better |
| ta | Part 4 pronunciation | 0.327 | 0.367 | -0.040 [-0.086, +0.004] | 120 | n.s. |
| ta | WavLM-SV | 0.953 | 0.951 | +0.002 [-0.002, +0.006] | 120 | n.s. |
| ta | Whisper CER | 0.147 | 0.146 | +0.000 [-0.016, +0.017] | 120 | n.s. |
| bho | WavLM-SV | 0.958 | 0.956 | +0.002 [+0.000, +0.004] | 360 | better |
| bho | Whisper CER | 0.210 | 0.201 | +0.009 [-0.000, +0.017] | 360 | n.s. |
| bho | main-ASR CER | 0.139 | 0.134 | +0.005 [+0.002, +0.008] | 360 | worse |
| en | WavLM-SV | 0.959 | 0.955 | +0.004 [+0.000, +0.007] | 120 | better |
| en | Whisper CER | 0.004 | 0.002 | +0.002 [+0.000, +0.005] | 120 | n.s. |

vs proposed system (trained Seed-VC + trained OmniVoice, blend 0.5):

| language | measure | candidate | reference | diff [95% CI] | n | verdict |
|---|---|---|---|---|---|---|
| hi | Part 4 naturalness | 4.096 | 4.089 | +0.007 [-0.023, +0.039] | 120 | n.s. |
| hi | Part 4 speaker similarity | 7.194 | 6.240 | +0.954 [+0.786, +1.122] | 120 | better |
| hi | Part 4 pronunciation | 0.415 | 0.441 | -0.026 [-0.059, +0.006] | 120 | n.s. |
| hi | WavLM-SV | 0.960 | 0.952 | +0.008 [+0.004, +0.011] | 120 | better |
| hi | Whisper CER | 0.091 | 0.088 | +0.003 [-0.014, +0.020] | 120 | n.s. |
| ta | Part 4 naturalness | 3.888 | 3.898 | -0.010 [-0.036, +0.019] | 120 | n.s. |
| ta | Part 4 speaker similarity | 6.577 | 5.861 | +0.717 [+0.568, +0.886] | 120 | better |
| ta | Part 4 pronunciation | 0.327 | 0.361 | -0.034 [-0.076, +0.014] | 120 | n.s. |
| ta | WavLM-SV | 0.953 | 0.945 | +0.008 [+0.003, +0.013] | 120 | better |
| ta | Whisper CER | 0.147 | 0.148 | -0.001 [-0.022, +0.017] | 120 | n.s. |
| bho | WavLM-SV | 0.958 | 0.955 | +0.004 [+0.002, +0.005] | 360 | better |
| bho | Whisper CER | 0.210 | 0.198 | +0.012 [+0.005, +0.018] | 360 | worse |
| bho | main-ASR CER | 0.139 | 0.136 | +0.003 [-0.000, +0.006] | 360 | n.s. |
| en | WavLM-SV | 0.959 | 0.954 | +0.005 [+0.001, +0.008] | 120 | better |
| en | Whisper CER | 0.004 | 0.001 | +0.003 [+0.000, +0.005] | 120 | worse |

vs zero-shot cascade (untrained OmniVoice, untrained Seed-VC):

| language | measure | candidate | reference | diff [95% CI] | n | verdict |
|---|---|---|---|---|---|---|
| hi | Part 4 naturalness | 4.096 | 4.082 | +0.014 [-0.022, +0.048] | 120 | n.s. |
| hi | Part 4 speaker similarity | 7.194 | 6.921 | +0.273 [+0.160, +0.387] | 120 | better |
| hi | Part 4 pronunciation | 0.415 | 0.396 | +0.019 [-0.015, +0.057] | 120 | n.s. |
| hi | WavLM-SV | 0.960 | 0.958 | +0.002 [-0.001, +0.006] | 120 | n.s. |
| hi | Whisper CER | 0.091 | 0.107 | -0.015 [-0.033, +0.003] | 120 | n.s. |
| ta | Part 4 naturalness | 3.888 | 3.869 | +0.019 [-0.011, +0.056] | 120 | n.s. |
| ta | Part 4 speaker similarity | 6.577 | 6.721 | -0.143 [-0.287, -0.013] | 120 | worse |
| ta | Part 4 pronunciation | 0.327 | 0.335 | -0.008 [-0.066, +0.052] | 120 | n.s. |
| ta | WavLM-SV | 0.953 | 0.957 | -0.004 [-0.007, -0.000] | 120 | worse |
| ta | Whisper CER | 0.147 | 0.131 | +0.015 [-0.002, +0.034] | 120 | n.s. |
| bho | WavLM-SV | 0.958 | 0.957 | +0.001 [-0.000, +0.003] | 360 | n.s. |
| bho | Whisper CER | 0.210 | 0.222 | -0.012 [-0.021, -0.004] | 360 | better |
| bho | main-ASR CER | 0.139 | 0.163 | -0.023 [-0.028, -0.018] | 360 | better |
| en | WavLM-SV | 0.959 | 0.963 | -0.004 [-0.008, -0.001] | 120 | worse |
| en | Whisper CER | 0.004 | 0.014 | -0.010 [-0.018, -0.004] | 120 | better |


## codebook-independent + blend-back 0.75 + separate guidance (voice 3, donor 0.5)

vs codebook-independent + adapter blend-back 0.75:

| language | measure | candidate | reference | diff [95% CI] | n | verdict |
|---|---|---|---|---|---|---|
| hi | Part 4 naturalness | 4.100 | 4.063 | +0.037 [+0.007, +0.069] | 120 | better |
| hi | Part 4 speaker similarity | 7.110 | 6.736 | +0.374 [+0.283, +0.475] | 120 | better |
| hi | Part 4 pronunciation | 0.403 | 0.407 | -0.004 [-0.028, +0.019] | 120 | n.s. |
| hi | WavLM-SV | 0.961 | 0.957 | +0.004 [+0.001, +0.007] | 120 | better |
| hi | Whisper CER | 0.101 | 0.085 | +0.017 [+0.004, +0.030] | 120 | worse |
| ta | Part 4 naturalness | 3.887 | 3.865 | +0.022 [-0.006, +0.045] | 120 | n.s. |
| ta | Part 4 speaker similarity | 6.549 | 6.224 | +0.325 [+0.212, +0.444] | 120 | better |
| ta | Part 4 pronunciation | 0.337 | 0.381 | -0.044 [-0.089, -0.000] | 120 | worse |
| ta | WavLM-SV | 0.955 | 0.951 | +0.004 [+0.001, +0.008] | 120 | better |
| ta | Whisper CER | 0.153 | 0.145 | +0.008 [-0.009, +0.026] | 120 | n.s. |
| bho | WavLM-SV | 0.959 | 0.957 | +0.003 [+0.001, +0.004] | 360 | better |
| bho | Whisper CER | 0.212 | 0.198 | +0.014 [+0.005, +0.023] | 360 | worse |
| bho | main-ASR CER | 0.140 | 0.135 | +0.006 [+0.003, +0.009] | 360 | worse |
| en | WavLM-SV | 0.962 | 0.956 | +0.006 [+0.003, +0.010] | 120 | better |
| en | Whisper CER | 0.011 | 0.002 | +0.010 [+0.002, +0.025] | 120 | worse |

vs codebook-independent OmniVoice (current bank, blend 0.5):

| language | measure | candidate | reference | diff [95% CI] | n | verdict |
|---|---|---|---|---|---|---|
| hi | Part 4 naturalness | 4.100 | 4.089 | +0.011 [-0.019, +0.045] | 120 | n.s. |
| hi | Part 4 speaker similarity | 7.110 | 6.454 | +0.656 [+0.511, +0.808] | 120 | better |
| hi | Part 4 pronunciation | 0.403 | 0.444 | -0.041 [-0.074, -0.008] | 120 | worse |
| hi | WavLM-SV | 0.961 | 0.954 | +0.007 [+0.003, +0.011] | 120 | better |
| hi | Whisper CER | 0.101 | 0.093 | +0.009 [-0.009, +0.026] | 120 | n.s. |
| ta | Part 4 naturalness | 3.887 | 3.905 | -0.019 [-0.047, +0.008] | 120 | n.s. |
| ta | Part 4 speaker similarity | 6.549 | 5.877 | +0.672 [+0.511, +0.841] | 120 | better |
| ta | Part 4 pronunciation | 0.337 | 0.332 | +0.005 [-0.044, +0.051] | 120 | n.s. |
| ta | WavLM-SV | 0.955 | 0.946 | +0.009 [+0.005, +0.014] | 120 | better |
| ta | Whisper CER | 0.153 | 0.138 | +0.015 [-0.002, +0.032] | 120 | n.s. |
| bho | WavLM-SV | 0.959 | 0.955 | +0.005 [+0.003, +0.006] | 360 | better |
| bho | Whisper CER | 0.212 | 0.200 | +0.012 [+0.003, +0.021] | 360 | worse |
| bho | main-ASR CER | 0.140 | 0.139 | +0.001 [-0.002, +0.005] | 360 | n.s. |
| en | WavLM-SV | 0.962 | 0.957 | +0.005 [+0.002, +0.008] | 120 | better |
| en | Whisper CER | 0.011 | 0.002 | +0.009 [+0.002, +0.025] | 120 | worse |

vs proposed system (trained Seed-VC + trained OmniVoice, blend 0.5):

| language | measure | candidate | reference | diff [95% CI] | n | verdict |
|---|---|---|---|---|---|---|
| hi | Part 4 naturalness | 4.100 | 4.089 | +0.011 [-0.021, +0.044] | 120 | n.s. |
| hi | Part 4 speaker similarity | 7.110 | 6.240 | +0.870 [+0.695, +1.061] | 120 | better |
| hi | Part 4 pronunciation | 0.403 | 0.441 | -0.038 [-0.078, +0.001] | 120 | n.s. |
| hi | WavLM-SV | 0.961 | 0.952 | +0.009 [+0.005, +0.012] | 120 | better |
| hi | Whisper CER | 0.101 | 0.088 | +0.013 [-0.002, +0.029] | 120 | n.s. |
| ta | Part 4 naturalness | 3.887 | 3.898 | -0.011 [-0.039, +0.015] | 120 | n.s. |
| ta | Part 4 speaker similarity | 6.549 | 5.861 | +0.688 [+0.553, +0.843] | 120 | better |
| ta | Part 4 pronunciation | 0.337 | 0.361 | -0.024 [-0.075, +0.033] | 120 | n.s. |
| ta | WavLM-SV | 0.955 | 0.945 | +0.010 [+0.006, +0.015] | 120 | better |
| ta | Whisper CER | 0.153 | 0.148 | +0.005 [-0.011, +0.021] | 120 | n.s. |
| bho | WavLM-SV | 0.959 | 0.955 | +0.005 [+0.003, +0.006] | 360 | better |
| bho | Whisper CER | 0.212 | 0.198 | +0.014 [+0.005, +0.023] | 360 | worse |
| bho | main-ASR CER | 0.140 | 0.136 | +0.004 [+0.001, +0.007] | 360 | worse |
| en | WavLM-SV | 0.962 | 0.954 | +0.008 [+0.005, +0.012] | 120 | better |
| en | Whisper CER | 0.011 | 0.001 | +0.010 [+0.002, +0.025] | 120 | worse |

vs zero-shot cascade (untrained OmniVoice, untrained Seed-VC):

| language | measure | candidate | reference | diff [95% CI] | n | verdict |
|---|---|---|---|---|---|---|
| hi | Part 4 naturalness | 4.100 | 4.082 | +0.019 [-0.013, +0.050] | 120 | n.s. |
| hi | Part 4 speaker similarity | 7.110 | 6.921 | +0.189 [+0.075, +0.305] | 120 | better |
| hi | Part 4 pronunciation | 0.403 | 0.396 | +0.007 [-0.026, +0.040] | 120 | n.s. |
| hi | WavLM-SV | 0.961 | 0.958 | +0.003 [-0.000, +0.006] | 120 | n.s. |
| hi | Whisper CER | 0.101 | 0.107 | -0.005 [-0.021, +0.011] | 120 | n.s. |
| ta | Part 4 naturalness | 3.887 | 3.869 | +0.017 [-0.013, +0.050] | 120 | n.s. |
| ta | Part 4 speaker similarity | 6.549 | 6.721 | -0.171 [-0.292, -0.051] | 120 | worse |
| ta | Part 4 pronunciation | 0.337 | 0.335 | +0.002 [-0.054, +0.059] | 120 | n.s. |
| ta | WavLM-SV | 0.955 | 0.957 | -0.002 [-0.005, +0.001] | 120 | n.s. |
| ta | Whisper CER | 0.153 | 0.131 | +0.021 [+0.005, +0.039] | 120 | worse |
| bho | WavLM-SV | 0.959 | 0.957 | +0.002 [+0.000, +0.004] | 360 | better |
| bho | Whisper CER | 0.212 | 0.222 | -0.010 [-0.019, +0.001] | 360 | n.s. |
| bho | main-ASR CER | 0.140 | 0.163 | -0.022 [-0.028, -0.017] | 360 | better |
| en | WavLM-SV | 0.962 | 0.963 | -0.001 [-0.004, +0.002] | 120 | n.s. |
| en | Whisper CER | 0.011 | 0.014 | -0.003 [-0.014, +0.012] | 120 | n.s. |

