# Round 3: more conversational + longer training targets (all under the final inference recipe)

Reference = P_G_beta075_g (current final model, round 2). v4b, 720 items. Part 4 columns = mean over hi + ta; WavLM-SV / Whisper CER / UTMOS = mean over the 4 languages. Predicted measures only; no listening test.

| system | P4 natural | P4 speaker sim | P4 pron | UTMOS | WavLM-SV | Whisper CER | Bho Whisper CER | n |
|---|---|---|---|---|---|---|---|---|
| P_G_beta075_g | 3.994 | 6.858 | 0.379 | 2.634 | 0.959 | 0.109 | 0.203 | 720 |
| R3_c1_conv_25k | 3.993 | 6.849 | 0.367 | 2.613 | 0.959 | 0.116 | 0.214 | 720 |
| R3_c1_conv_55k | 3.994 | 6.877 | 0.374 | 2.625 | 0.960 | 0.129 | 0.215 | 720 |
| R3_c1_conv_55k_b1 | 3.978 | 6.492 | 0.379 | 2.615 | 0.957 | 0.116 | 0.220 | 720 |
| R3_c2_conv_long_25k | 3.996 | 6.802 | 0.373 | 2.613 | 0.957 | 0.114 | 0.204 | 720 |
| R3_c2_conv_long_50k | 3.979 | 6.908 | 0.382 | 2.612 | 0.959 | 0.113 | 0.204 | 720 |
| R3_c3_strong_long_25k | 4.004 | 6.870 | 0.363 | 2.598 | 0.959 | 0.111 | 0.207 | 720 |
| R3_c3_strong_long_50k | 3.988 | 6.824 | 0.391 | 2.602 | 0.959 | 0.110 | 0.205 | 720 |
| R3_c4_orig_long_25k | 3.989 | 6.816 | 0.374 | 2.605 | 0.958 | 0.110 | 0.201 | 720 |
| R3_c4_orig_long_55k | 4.005 | 6.851 | 0.391 | 2.605 | 0.959 | 0.112 | 0.199 | 720 |
| R3_c4_orig_long_55k_b1 | 4.009 | 6.454 | 0.389 | 2.635 | 0.957 | 0.110 | 0.197 | 720 |
| R3_c5_conv_long_base_25k | 3.952 | 6.838 | 0.348 | 2.636 | 0.956 | 0.114 | 0.198 | 720 |
| R3_c5_conv_long_base_50k | 3.973 | 6.826 | 0.378 | 2.654 | 0.959 | 0.113 | 0.203 | 720 |
| R3_c6_conv_long_nogop_25k | 3.996 | 6.869 | 0.378 | 2.615 | 0.959 | 0.115 | 0.208 | 720 |
| R3_c6_conv_long_nogop_55k | 3.981 | 6.874 | 0.382 | 2.620 | 0.960 | 0.116 | 0.214 | 720 |
| R3_c6_conv_long_nogop_55k_b1 | 3.975 | 6.628 | 0.399 | 2.632 | 0.958 | 0.118 | 0.217 | 720 |

## Paired vs P_G_beta075_g (better / worse = 95% CI excludes 0)

- **R3_c1_conv_25k**: hi p4_naturalness -0.015 [-0.040, +0.011] n.s.; hi p4_speaker_similarity +0.007 [-0.086, +0.102] n.s.; hi p4_pronunciation -0.009 [-0.028, +0.008] n.s.; hi utmos -0.040 [-0.106, +0.026] n.s.; hi sim -0.001 [-0.004, +0.001] n.s.; hi cer +0.002 [-0.015, +0.017] n.s.; ta p4_naturalness +0.011 [-0.013, +0.033] n.s.; ta p4_speaker_similarity -0.027 [-0.116, +0.067] n.s.; ta p4_pronunciation -0.013 [-0.057, +0.031] n.s.; ta utmos -0.013 [-0.081, +0.052] n.s.; ta sim +0.000 [-0.003, +0.004] n.s.; ta cer +0.012 [-0.004, +0.030] n.s.; bho sim -0.000 [-0.002, +0.001] n.s.; bho cer +0.011 [+0.004, +0.019] worse; bho cer_main +0.003 [+0.000, +0.006] worse; bho utmos -0.016 [-0.050, +0.018] n.s.; en sim +0.004 [+0.001, +0.007] better; en cer +0.001 [-0.001, +0.005] n.s.; en utmos -0.017 [-0.089, +0.049] n.s.
- **R3_c1_conv_55k**: hi p4_naturalness -0.009 [-0.035, +0.017] n.s.; hi p4_speaker_similarity +0.016 [-0.068, +0.109] n.s.; hi p4_pronunciation -0.009 [-0.028, +0.009] n.s.; hi utmos -0.072 [-0.130, -0.016] worse; hi sim +0.002 [-0.001, +0.005] n.s.; hi cer -0.000 [-0.012, +0.012] n.s.; ta p4_naturalness +0.008 [-0.018, +0.032] n.s.; ta p4_speaker_similarity +0.021 [-0.070, +0.114] n.s.; ta p4_pronunciation +0.000 [-0.041, +0.041] n.s.; ta utmos -0.009 [-0.093, +0.069] n.s.; ta sim +0.001 [-0.002, +0.004] n.s.; ta cer +0.065 [+0.001, +0.185] worse; bho sim -0.001 [-0.003, +0.000] n.s.; bho cer +0.012 [+0.005, +0.019] worse; bho cer_main +0.004 [+0.001, +0.008] worse; bho utmos +0.013 [-0.020, +0.047] n.s.; en sim +0.002 [-0.001, +0.005] n.s.; en cer +0.002 [-0.000, +0.006] n.s.; en utmos +0.030 [-0.027, +0.094] n.s.
- **R3_c1_conv_55k_b1**: hi p4_naturalness -0.033 [-0.068, +0.001] n.s.; hi p4_speaker_similarity -0.373 [-0.577, -0.182] worse; hi p4_pronunciation +0.015 [-0.017, +0.051] n.s.; hi utmos -0.089 [-0.159, -0.015] worse; hi sim -0.006 [-0.010, -0.002] worse; hi cer +0.002 [-0.014, +0.018] n.s.; ta p4_naturalness -0.000 [-0.028, +0.027] n.s.; ta p4_speaker_similarity -0.360 [-0.531, -0.215] worse; ta p4_pronunciation -0.014 [-0.063, +0.038] n.s.; ta utmos -0.018 [-0.090, +0.050] n.s.; ta sim -0.004 [-0.008, +0.001] n.s.; ta cer +0.006 [-0.009, +0.022] n.s.; bho sim -0.003 [-0.004, -0.001] worse; bho cer +0.017 [+0.003, +0.038] worse; bho cer_main +0.004 [+0.000, +0.007] worse; bho utmos -0.005 [-0.039, +0.032] n.s.; en sim +0.004 [+0.001, +0.006] better; en cer -0.000 [-0.001, +0.001] n.s.; en utmos +0.036 [-0.039, +0.113] n.s.
- **R3_c2_conv_long_25k**: hi p4_naturalness +0.010 [-0.017, +0.037] n.s.; hi p4_speaker_similarity -0.090 [-0.201, +0.025] n.s.; hi p4_pronunciation -0.003 [-0.030, +0.023] n.s.; hi utmos -0.055 [-0.124, +0.009] n.s.; hi sim -0.002 [-0.005, +0.002] n.s.; hi cer -0.001 [-0.016, +0.013] n.s.; ta p4_naturalness -0.006 [-0.028, +0.016] n.s.; ta p4_speaker_similarity -0.022 [-0.119, +0.080] n.s.; ta p4_pronunciation -0.008 [-0.060, +0.044] n.s.; ta utmos -0.020 [-0.087, +0.043] n.s.; ta sim -0.002 [-0.005, +0.002] n.s.; ta cer +0.018 [+0.003, +0.035] worse; bho sim +0.000 [-0.002, +0.002] n.s.; bho cer +0.001 [-0.006, +0.008] n.s.; bho cer_main +0.006 [+0.002, +0.009] worse; bho utmos -0.030 [-0.068, +0.006] n.s.; en sim -0.002 [-0.005, +0.001] n.s.; en cer +0.001 [-0.001, +0.003] n.s.; en utmos +0.022 [-0.035, +0.080] n.s.
- **R3_c2_conv_long_50k**: hi p4_naturalness -0.016 [-0.038, +0.007] n.s.; hi p4_speaker_similarity -0.001 [-0.083, +0.085] n.s.; hi p4_pronunciation -0.022 [-0.045, +0.000] n.s.; hi utmos -0.067 [-0.132, -0.003] worse; hi sim -0.000 [-0.004, +0.003] n.s.; hi cer +0.001 [-0.015, +0.017] n.s.; ta p4_naturalness -0.015 [-0.039, +0.008] n.s.; ta p4_speaker_similarity +0.101 [+0.008, +0.189] better; ta p4_pronunciation +0.028 [-0.026, +0.078] n.s.; ta utmos -0.006 [-0.079, +0.065] n.s.; ta sim -0.000 [-0.003, +0.003] n.s.; ta cer +0.011 [-0.004, +0.028] n.s.; bho sim +0.000 [-0.001, +0.002] n.s.; bho cer +0.001 [-0.006, +0.008] n.s.; bho cer_main +0.004 [+0.001, +0.007] worse; bho utmos -0.014 [-0.051, +0.024] n.s.; en sim +0.002 [-0.001, +0.005] n.s.; en cer +0.002 [-0.001, +0.005] n.s.; en utmos -0.003 [-0.077, +0.063] n.s.
- **R3_c3_strong_long_25k**: hi p4_naturalness -0.001 [-0.026, +0.023] n.s.; hi p4_speaker_similarity +0.081 [-0.006, +0.177] n.s.; hi p4_pronunciation -0.031 [-0.064, +0.002] n.s.; hi utmos -0.088 [-0.158, -0.020] worse; hi sim +0.000 [-0.003, +0.003] n.s.; hi cer -0.001 [-0.018, +0.014] n.s.; ta p4_naturalness +0.021 [-0.003, +0.046] n.s.; ta p4_speaker_similarity -0.059 [-0.154, +0.036] n.s.; ta p4_pronunciation -0.001 [-0.045, +0.047] n.s.; ta utmos -0.046 [-0.110, +0.016] n.s.; ta sim +0.001 [-0.002, +0.004] n.s.; ta cer +0.001 [-0.011, +0.015] n.s.; bho sim -0.001 [-0.003, +0.000] n.s.; bho cer +0.005 [-0.003, +0.013] n.s.; bho cer_main +0.003 [-0.000, +0.005] n.s.; bho utmos -0.001 [-0.039, +0.033] n.s.; en sim +0.000 [-0.003, +0.002] n.s.; en cer +0.001 [-0.001, +0.005] n.s.; en utmos -0.007 [-0.072, +0.067] n.s.
- **R3_c3_strong_long_50k**: hi p4_naturalness -0.010 [-0.036, +0.016] n.s.; hi p4_speaker_similarity +0.036 [-0.049, +0.125] n.s.; hi p4_pronunciation -0.003 [-0.025, +0.018] n.s.; hi utmos -0.066 [-0.138, +0.009] n.s.; hi sim +0.002 [-0.001, +0.004] n.s.; hi cer -0.006 [-0.022, +0.009] n.s.; ta p4_naturalness -0.003 [-0.026, +0.020] n.s.; ta p4_speaker_similarity -0.105 [-0.200, +0.003] n.s.; ta p4_pronunciation +0.028 [-0.027, +0.074] n.s.; ta utmos -0.031 [-0.103, +0.038] n.s.; ta sim -0.001 [-0.004, +0.002] n.s.; ta cer +0.008 [-0.005, +0.023] n.s.; bho sim +0.001 [-0.001, +0.003] n.s.; bho cer +0.003 [-0.006, +0.012] n.s.; bho cer_main +0.001 [-0.001, +0.004] n.s.; bho utmos -0.033 [-0.069, +0.003] n.s.; en sim +0.000 [-0.003, +0.003] n.s.; en cer -0.001 [-0.002, +0.000] n.s.; en utmos +0.002 [-0.066, +0.077] n.s.
- **R3_c4_orig_long_25k**: hi p4_naturalness -0.013 [-0.040, +0.012] n.s.; hi p4_speaker_similarity -0.020 [-0.137, +0.088] n.s.; hi p4_pronunciation +0.001 [-0.021, +0.026] n.s.; hi utmos -0.091 [-0.148, -0.032] worse; hi sim -0.001 [-0.004, +0.002] n.s.; hi cer -0.008 [-0.023, +0.006] n.s.; ta p4_naturalness +0.003 [-0.024, +0.028] n.s.; ta p4_speaker_similarity -0.066 [-0.174, +0.038] n.s.; ta p4_pronunciation -0.010 [-0.056, +0.039] n.s.; ta utmos -0.023 [-0.088, +0.042] n.s.; ta sim -0.001 [-0.004, +0.003] n.s.; ta cer +0.012 [-0.007, +0.030] n.s.; bho sim -0.000 [-0.002, +0.002] n.s.; bho cer -0.002 [-0.009, +0.006] n.s.; bho cer_main +0.003 [-0.000, +0.006] n.s.; bho utmos +0.002 [-0.034, +0.039] n.s.; en sim -0.000 [-0.004, +0.003] n.s.; en cer -0.000 [-0.002, +0.002] n.s.; en utmos -0.003 [-0.080, +0.074] n.s.
- **R3_c4_orig_long_55k**: hi p4_naturalness +0.002 [-0.028, +0.033] n.s.; hi p4_speaker_similarity +0.040 [-0.067, +0.138] n.s.; hi p4_pronunciation -0.014 [-0.034, +0.005] n.s.; hi utmos -0.064 [-0.129, +0.001] n.s.; hi sim +0.001 [-0.003, +0.004] n.s.; hi cer +0.004 [-0.011, +0.018] n.s.; ta p4_naturalness +0.020 [-0.003, +0.040] n.s.; ta p4_speaker_similarity -0.055 [-0.144, +0.035] n.s.; ta p4_pronunciation +0.038 [-0.006, +0.085] n.s.; ta utmos -0.014 [-0.077, +0.054] n.s.; ta sim -0.001 [-0.004, +0.002] n.s.; ta cer +0.013 [-0.000, +0.026] n.s.; bho sim +0.001 [-0.001, +0.002] n.s.; bho cer -0.003 [-0.010, +0.004] n.s.; bho cer_main +0.003 [+0.000, +0.006] worse; bho utmos -0.002 [-0.040, +0.036] n.s.; en sim +0.000 [-0.003, +0.003] n.s.; en cer -0.001 [-0.002, +0.000] n.s.; en utmos -0.036 [-0.108, +0.036] n.s.
- **R3_c4_orig_long_55k_b1**: hi p4_naturalness +0.014 [-0.023, +0.048] n.s.; hi p4_speaker_similarity -0.347 [-0.520, -0.173] worse; hi p4_pronunciation +0.028 [-0.006, +0.066] n.s.; hi utmos -0.048 [-0.108, +0.019] n.s.; hi sim -0.006 [-0.010, -0.002] worse; hi cer -0.002 [-0.019, +0.013] n.s.; ta p4_naturalness +0.015 [-0.017, +0.044] n.s.; ta p4_speaker_similarity -0.463 [-0.640, -0.287] worse; ta p4_pronunciation -0.008 [-0.063, +0.049] n.s.; ta utmos +0.011 [-0.069, +0.087] n.s.; ta sim -0.003 [-0.006, +0.000] n.s.; ta cer +0.011 [-0.003, +0.027] n.s.; bho sim -0.001 [-0.003, +0.001] n.s.; bho cer -0.005 [-0.013, +0.002] n.s.; bho cer_main +0.000 [-0.003, +0.004] n.s.; bho utmos +0.003 [-0.033, +0.041] n.s.; en sim +0.003 [-0.000, +0.006] n.s.; en cer -0.000 [-0.002, +0.001] n.s.; en utmos +0.038 [-0.027, +0.106] n.s.
- **R3_c5_conv_long_base_25k**: hi p4_naturalness -0.007 [-0.033, +0.020] n.s.; hi p4_speaker_similarity -0.090 [-0.192, +0.011] n.s.; hi p4_pronunciation -0.005 [-0.026, +0.017] n.s.; hi utmos -0.039 [-0.106, +0.028] n.s.; hi sim -0.001 [-0.004, +0.002] n.s.; hi cer -0.004 [-0.021, +0.011] n.s.; ta p4_naturalness -0.078 [-0.107, -0.053] worse; ta p4_speaker_similarity +0.050 [-0.096, +0.184] n.s.; ta p4_pronunciation -0.057 [-0.112, -0.008] worse; ta utmos -0.006 [-0.068, +0.059] n.s.; ta sim -0.003 [-0.006, +0.001] n.s.; ta cer +0.025 [+0.008, +0.041] worse; bho sim -0.002 [-0.004, -0.000] worse; bho cer -0.005 [-0.012, +0.002] n.s.; bho cer_main +0.006 [+0.003, +0.009] worse; bho utmos -0.009 [-0.044, +0.025] n.s.; en sim -0.004 [-0.008, -0.000] worse; en cer +0.002 [-0.001, +0.005] n.s.; en utmos +0.060 [-0.010, +0.129] n.s.
- **R3_c5_conv_long_base_50k**: hi p4_naturalness -0.019 [-0.044, +0.003] n.s.; hi p4_speaker_similarity -0.028 [-0.129, +0.062] n.s.; hi p4_pronunciation +0.008 [-0.017, +0.034] n.s.; hi utmos -0.013 [-0.078, +0.054] n.s.; hi sim +0.000 [-0.002, +0.003] n.s.; hi cer -0.001 [-0.016, +0.014] n.s.; ta p4_naturalness -0.024 [-0.053, +0.003] n.s.; ta p4_speaker_similarity -0.037 [-0.127, +0.045] n.s.; ta p4_pronunciation -0.008 [-0.062, +0.043] n.s.; ta utmos -0.010 [-0.088, +0.064] n.s.; ta sim -0.001 [-0.003, +0.002] n.s.; ta cer +0.014 [-0.001, +0.031] n.s.; bho sim -0.000 [-0.002, +0.001] n.s.; bho cer +0.001 [-0.007, +0.008] n.s.; bho cer_main +0.006 [+0.002, +0.009] worse; bho utmos +0.022 [-0.013, +0.061] n.s.; en sim +0.001 [-0.002, +0.003] n.s.; en cer +0.001 [-0.001, +0.004] n.s.; en utmos +0.082 [+0.018, +0.153] better
- **R3_c6_conv_long_nogop_25k**: hi p4_naturalness +0.001 [-0.020, +0.022] n.s.; hi p4_speaker_similarity -0.013 [-0.114, +0.084] n.s.; hi p4_pronunciation -0.005 [-0.030, +0.018] n.s.; hi utmos -0.051 [-0.116, +0.012] n.s.; hi sim -0.000 [-0.003, +0.003] n.s.; hi cer +0.000 [-0.016, +0.016] n.s.; ta p4_naturalness +0.003 [-0.022, +0.026] n.s.; ta p4_speaker_similarity +0.034 [-0.055, +0.124] n.s.; ta p4_pronunciation +0.004 [-0.054, +0.058] n.s.; ta utmos -0.033 [-0.109, +0.043] n.s.; ta sim -0.001 [-0.005, +0.002] n.s.; ta cer +0.016 [+0.000, +0.034] worse; bho sim +0.000 [-0.001, +0.002] n.s.; bho cer +0.006 [-0.002, +0.013] n.s.; bho cer_main +0.004 [+0.001, +0.007] worse; bho utmos -0.007 [-0.045, +0.029] n.s.; en sim +0.003 [+0.000, +0.006] better; en cer +0.003 [-0.000, +0.006] n.s.; en utmos +0.016 [-0.049, +0.083] n.s.
- **R3_c6_conv_long_nogop_55k**: hi p4_naturalness -0.026 [-0.053, +0.001] n.s.; hi p4_speaker_similarity +0.010 [-0.062, +0.085] n.s.; hi p4_pronunciation -0.014 [-0.035, +0.006] n.s.; hi utmos -0.074 [-0.144, -0.011] worse; hi sim +0.001 [-0.002, +0.003] n.s.; hi cer +0.002 [-0.012, +0.017] n.s.; ta p4_naturalness -0.001 [-0.030, +0.025] n.s.; ta p4_speaker_similarity +0.022 [-0.063, +0.110] n.s.; ta p4_pronunciation +0.020 [-0.031, +0.072] n.s.; ta utmos +0.002 [-0.077, +0.076] n.s.; ta sim -0.001 [-0.004, +0.003] n.s.; ta cer +0.011 [-0.003, +0.026] n.s.; bho sim +0.000 [-0.001, +0.002] n.s.; bho cer +0.012 [+0.001, +0.026] worse; bho cer_main +0.006 [+0.002, +0.009] worse; bho utmos -0.010 [-0.044, +0.023] n.s.; en sim +0.003 [+0.001, +0.006] better; en cer +0.002 [-0.001, +0.007] n.s.; en utmos +0.026 [-0.048, +0.099] n.s.
- **R3_c6_conv_long_nogop_55k_b1**: hi p4_naturalness -0.028 [-0.062, +0.006] n.s.; hi p4_speaker_similarity -0.280 [-0.440, -0.124] worse; hi p4_pronunciation +0.022 [-0.009, +0.057] n.s.; hi utmos -0.045 [-0.119, +0.031] n.s.; hi sim -0.005 [-0.009, -0.001] worse; hi cer +0.001 [-0.017, +0.019] n.s.; ta p4_naturalness -0.011 [-0.049, +0.019] n.s.; ta p4_speaker_similarity -0.182 [-0.294, -0.075] worse; ta p4_pronunciation +0.018 [-0.036, +0.072] n.s.; ta utmos +0.035 [-0.040, +0.106] n.s.; ta sim -0.000 [-0.003, +0.003] n.s.; ta cer +0.015 [+0.001, +0.031] worse; bho sim +0.000 [-0.001, +0.002] n.s.; bho cer +0.014 [+0.006, +0.022] worse; bho cer_main +0.009 [+0.005, +0.013] worse; bho utmos +0.020 [-0.016, +0.054] n.s.; en sim +0.003 [-0.000, +0.006] n.s.; en cer +0.003 [-0.002, +0.012] n.s.; en utmos -0.018 [-0.092, +0.048] n.s.

## Gold long sentences (normalised text; final inference recipe incl. chunking)

| version | digit recall | all digits heard | CER long set | n |
|---|---|---|---|---|
| R3_c1_conv_25k | 0.906 | 0.807 | 0.618 | 264 / 160 |
| R3_c1_conv_25k_J | 0.915 | 0.837 | 0.614 | 264 / 160 |
| R3_c1_conv_55k | 0.908 | 0.841 | 0.624 | 264 / 160 |
| R3_c1_conv_55k_b1 | 0.885 | 0.792 | 0.629 | 264 / 160 |
| R3_c2_conv_long_25k | 0.910 | 0.845 | 0.614 | 264 / 160 |
| R3_c2_conv_long_25k_J | 0.922 | 0.848 | 0.599 | 264 / 160 |
| R3_c2_conv_long_50k | 0.911 | 0.837 | 0.608 | 264 / 160 |
| R3_c3_strong_long_25k | 0.910 | 0.830 | 0.618 | 264 / 160 |
| R3_c3_strong_long_25k_J | 0.900 | 0.841 | 0.619 | 264 / 160 |
| R3_c3_strong_long_50k | 0.922 | 0.841 | 0.621 | 264 / 160 |
| R3_c4_orig_long_25k | 0.897 | 0.845 | 0.619 | 264 / 160 |
| R3_c4_orig_long_25k_J | 0.929 | 0.883 | 0.598 | 264 / 160 |
| R3_c4_orig_long_55k | 0.912 | 0.845 | 0.623 | 264 / 160 |
| R3_c4_orig_long_55k_b1 | 0.891 | 0.818 | 0.637 | 264 / 160 |
| R3_c5_conv_long_base_25k | 0.897 | 0.845 | 0.622 | 264 / 160 |
| R3_c5_conv_long_base_25k_J | 0.916 | 0.879 | 0.601 | 264 / 160 |
| R3_c5_conv_long_base_50k | 0.915 | 0.848 | 0.603 | 264 / 160 |
| R3_c6_conv_long_nogop_25k | 0.906 | 0.833 | 0.632 | 264 / 160 |
| R3_c6_conv_long_nogop_25k_J | 0.925 | 0.852 | 0.617 | 264 / 160 |
| R3_c6_conv_long_nogop_55k | 0.926 | 0.845 | 0.624 | 264 / 160 |
| R3_c6_conv_long_nogop_55k_b1 | 0.913 | 0.814 | 0.621 | 264 / 160 |
| v2_chunks | 0.915 | 0.830 | 0.613 | 264 / 160 |
- R3_c1_conv_25k minus current final (v2), digit_recall (digit set): -0.009 [-0.042, +0.023] (n=264)
- R3_c1_conv_25k minus current final (v2), cer (long set): +0.005 [-0.015, +0.025] (n=160)
- R3_c1_conv_25k_J minus current final (v2), digit_recall (digit set): -0.000 [-0.033, +0.031] (n=264)
- R3_c1_conv_25k_J minus current final (v2), cer (long set): +0.001 [-0.021, +0.024] (n=160)
- R3_c1_conv_55k minus current final (v2), digit_recall (digit set): -0.007 [-0.037, +0.023] (n=264)
- R3_c1_conv_55k minus current final (v2), cer (long set): +0.010 [-0.005, +0.027] (n=160)
- R3_c1_conv_55k_b1 minus current final (v2), digit_recall (digit set): -0.030 [-0.059, -0.002] (n=264)
- R3_c1_conv_55k_b1 minus current final (v2), cer (long set): +0.016 [-0.003, +0.036] (n=160)
- R3_c2_conv_long_25k minus current final (v2), digit_recall (digit set): -0.004 [-0.042, +0.034] (n=264)
- R3_c2_conv_long_25k minus current final (v2), cer (long set): +0.000 [-0.020, +0.023] (n=160)
- R3_c2_conv_long_25k_J minus current final (v2), digit_recall (digit set): +0.008 [-0.023, +0.038] (n=264)
- R3_c2_conv_long_25k_J minus current final (v2), cer (long set): -0.015 [-0.037, +0.010] (n=160)
- R3_c2_conv_long_50k minus current final (v2), digit_recall (digit set): -0.004 [-0.040, +0.029] (n=264)
- R3_c2_conv_long_50k minus current final (v2), cer (long set): -0.005 [-0.026, +0.020] (n=160)
- R3_c3_strong_long_25k minus current final (v2), digit_recall (digit set): -0.005 [-0.036, +0.026] (n=264)
- R3_c3_strong_long_25k minus current final (v2), cer (long set): +0.005 [-0.015, +0.027] (n=160)
- R3_c3_strong_long_25k_J minus current final (v2), digit_recall (digit set): -0.014 [-0.051, +0.023] (n=264)
- R3_c3_strong_long_25k_J minus current final (v2), cer (long set): +0.005 [-0.018, +0.027] (n=160)
- R3_c3_strong_long_50k minus current final (v2), digit_recall (digit set): +0.007 [-0.017, +0.033] (n=264)
- R3_c3_strong_long_50k minus current final (v2), cer (long set): +0.007 [-0.013, +0.029] (n=160)
- R3_c4_orig_long_25k minus current final (v2), digit_recall (digit set): -0.017 [-0.049, +0.015] (n=264)
- R3_c4_orig_long_25k minus current final (v2), cer (long set): +0.005 [-0.014, +0.027] (n=160)
- R3_c4_orig_long_25k_J minus current final (v2), digit_recall (digit set): +0.014 [-0.021, +0.049] (n=264)
- R3_c4_orig_long_25k_J minus current final (v2), cer (long set): -0.016 [-0.036, +0.006] (n=160)
- R3_c4_orig_long_55k minus current final (v2), digit_recall (digit set): -0.003 [-0.030, +0.022] (n=264)
- R3_c4_orig_long_55k minus current final (v2), cer (long set): +0.010 [-0.009, +0.029] (n=160)
- R3_c4_orig_long_55k_b1 minus current final (v2), digit_recall (digit set): -0.024 [-0.058, +0.009] (n=264)
- R3_c4_orig_long_55k_b1 minus current final (v2), cer (long set): +0.023 [+0.003, +0.044] (n=160)
- R3_c5_conv_long_base_25k minus current final (v2), digit_recall (digit set): -0.018 [-0.056, +0.018] (n=264)
- R3_c5_conv_long_base_25k minus current final (v2), cer (long set): +0.009 [-0.012, +0.031] (n=160)
- R3_c5_conv_long_base_25k_J minus current final (v2), digit_recall (digit set): +0.001 [-0.036, +0.036] (n=264)
- R3_c5_conv_long_base_25k_J minus current final (v2), cer (long set): -0.012 [-0.033, +0.009] (n=160)
- R3_c5_conv_long_base_50k minus current final (v2), digit_recall (digit set): +0.001 [-0.032, +0.031] (n=264)
- R3_c5_conv_long_base_50k minus current final (v2), cer (long set): -0.010 [-0.028, +0.006] (n=160)
- R3_c6_conv_long_nogop_25k minus current final (v2), digit_recall (digit set): -0.009 [-0.038, +0.015] (n=264)
- R3_c6_conv_long_nogop_25k minus current final (v2), cer (long set): +0.019 [+0.000, +0.039] (n=160)
- R3_c6_conv_long_nogop_25k_J minus current final (v2), digit_recall (digit set): +0.010 [-0.018, +0.041] (n=264)
- R3_c6_conv_long_nogop_25k_J minus current final (v2), cer (long set): +0.004 [-0.017, +0.025] (n=160)
- R3_c6_conv_long_nogop_55k minus current final (v2), digit_recall (digit set): +0.011 [-0.015, +0.040] (n=264)
- R3_c6_conv_long_nogop_55k minus current final (v2), cer (long set): +0.011 [-0.008, +0.030] (n=160)
- R3_c6_conv_long_nogop_55k_b1 minus current final (v2), digit_recall (digit set): -0.002 [-0.038, +0.035] (n=264)
- R3_c6_conv_long_nogop_55k_b1 minus current final (v2), cer (long set): +0.007 [-0.012, +0.029] (n=160)
