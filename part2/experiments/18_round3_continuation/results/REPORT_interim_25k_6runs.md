# Round 3: more conversational + longer training targets (all under the final inference recipe)

Reference = P_G_beta075_g (current final model, round 2). v4b, 720 items. Part 4 columns = mean over hi + ta; WavLM-SV / Whisper CER / UTMOS = mean over the 4 languages. Predicted measures only; no listening test.

| system | P4 natural | P4 speaker sim | P4 pron | UTMOS | WavLM-SV | Whisper CER | Bho Whisper CER | n |
|---|---|---|---|---|---|---|---|---|
| P_G_beta075_g | 3.994 | 6.858 | 0.379 | 2.634 | 0.959 | 0.109 | 0.203 | 720 |
| R3_c1_conv_25k | 3.993 | 6.849 | 0.367 | 2.613 | 0.959 | 0.116 | 0.214 | 720 |
| R3_c2_conv_long_25k | 3.996 | 6.802 | 0.373 | 2.613 | 0.957 | 0.114 | 0.204 | 720 |
| R3_c3_strong_long_25k | 4.004 | 6.870 | 0.363 | 2.598 | 0.959 | 0.111 | 0.207 | 720 |
| R3_c4_orig_long_25k | 3.989 | 6.816 | 0.374 | 2.605 | 0.958 | 0.110 | 0.201 | 720 |
| R3_c5_conv_long_base_25k | 3.952 | 6.838 | 0.348 | 2.636 | 0.956 | 0.114 | 0.198 | 720 |
| R3_c6_conv_long_nogop_25k | 3.996 | 6.869 | 0.378 | 2.615 | 0.959 | 0.115 | 0.208 | 720 |

## Paired vs P_G_beta075_g (better / worse = 95% CI excludes 0)

- **R3_c1_conv_25k**: hi p4_naturalness -0.015 [-0.040, +0.011] n.s.; hi p4_speaker_similarity +0.007 [-0.086, +0.102] n.s.; hi p4_pronunciation -0.009 [-0.028, +0.008] n.s.; hi utmos -0.040 [-0.106, +0.026] n.s.; hi sim -0.001 [-0.004, +0.001] n.s.; hi cer +0.002 [-0.015, +0.017] n.s.; ta p4_naturalness +0.011 [-0.013, +0.033] n.s.; ta p4_speaker_similarity -0.027 [-0.116, +0.067] n.s.; ta p4_pronunciation -0.013 [-0.057, +0.031] n.s.; ta utmos -0.013 [-0.081, +0.052] n.s.; ta sim +0.000 [-0.003, +0.004] n.s.; ta cer +0.012 [-0.004, +0.030] n.s.; bho sim -0.000 [-0.002, +0.001] n.s.; bho cer +0.011 [+0.004, +0.019] worse; bho cer_main +0.003 [+0.000, +0.006] worse; bho utmos -0.016 [-0.050, +0.018] n.s.; en sim +0.004 [+0.001, +0.007] better; en cer +0.001 [-0.001, +0.005] n.s.; en utmos -0.017 [-0.089, +0.049] n.s.
- **R3_c2_conv_long_25k**: hi p4_naturalness +0.010 [-0.017, +0.037] n.s.; hi p4_speaker_similarity -0.090 [-0.201, +0.025] n.s.; hi p4_pronunciation -0.003 [-0.030, +0.023] n.s.; hi utmos -0.055 [-0.124, +0.009] n.s.; hi sim -0.002 [-0.005, +0.002] n.s.; hi cer -0.001 [-0.016, +0.013] n.s.; ta p4_naturalness -0.006 [-0.028, +0.016] n.s.; ta p4_speaker_similarity -0.022 [-0.119, +0.080] n.s.; ta p4_pronunciation -0.008 [-0.060, +0.044] n.s.; ta utmos -0.020 [-0.087, +0.043] n.s.; ta sim -0.002 [-0.005, +0.002] n.s.; ta cer +0.018 [+0.003, +0.035] worse; bho sim +0.000 [-0.002, +0.002] n.s.; bho cer +0.001 [-0.006, +0.008] n.s.; bho cer_main +0.006 [+0.002, +0.009] worse; bho utmos -0.030 [-0.068, +0.006] n.s.; en sim -0.002 [-0.005, +0.001] n.s.; en cer +0.001 [-0.001, +0.003] n.s.; en utmos +0.022 [-0.035, +0.080] n.s.
- **R3_c3_strong_long_25k**: hi p4_naturalness -0.001 [-0.026, +0.023] n.s.; hi p4_speaker_similarity +0.081 [-0.006, +0.177] n.s.; hi p4_pronunciation -0.031 [-0.064, +0.002] n.s.; hi utmos -0.088 [-0.158, -0.020] worse; hi sim +0.000 [-0.003, +0.003] n.s.; hi cer -0.001 [-0.018, +0.014] n.s.; ta p4_naturalness +0.021 [-0.003, +0.046] n.s.; ta p4_speaker_similarity -0.059 [-0.154, +0.036] n.s.; ta p4_pronunciation -0.001 [-0.045, +0.047] n.s.; ta utmos -0.046 [-0.110, +0.016] n.s.; ta sim +0.001 [-0.002, +0.004] n.s.; ta cer +0.001 [-0.011, +0.015] n.s.; bho sim -0.001 [-0.003, +0.000] n.s.; bho cer +0.005 [-0.003, +0.013] n.s.; bho cer_main +0.003 [-0.000, +0.005] n.s.; bho utmos -0.001 [-0.039, +0.033] n.s.; en sim +0.000 [-0.003, +0.002] n.s.; en cer +0.001 [-0.001, +0.005] n.s.; en utmos -0.007 [-0.072, +0.067] n.s.
- **R3_c4_orig_long_25k**: hi p4_naturalness -0.013 [-0.040, +0.012] n.s.; hi p4_speaker_similarity -0.020 [-0.137, +0.088] n.s.; hi p4_pronunciation +0.001 [-0.021, +0.026] n.s.; hi utmos -0.091 [-0.148, -0.032] worse; hi sim -0.001 [-0.004, +0.002] n.s.; hi cer -0.008 [-0.023, +0.006] n.s.; ta p4_naturalness +0.003 [-0.024, +0.028] n.s.; ta p4_speaker_similarity -0.066 [-0.174, +0.038] n.s.; ta p4_pronunciation -0.010 [-0.056, +0.039] n.s.; ta utmos -0.023 [-0.088, +0.042] n.s.; ta sim -0.001 [-0.004, +0.003] n.s.; ta cer +0.012 [-0.007, +0.030] n.s.; bho sim -0.000 [-0.002, +0.002] n.s.; bho cer -0.002 [-0.009, +0.006] n.s.; bho cer_main +0.003 [-0.000, +0.006] n.s.; bho utmos +0.002 [-0.034, +0.039] n.s.; en sim -0.000 [-0.004, +0.003] n.s.; en cer -0.000 [-0.002, +0.002] n.s.; en utmos -0.003 [-0.080, +0.074] n.s.
- **R3_c5_conv_long_base_25k**: hi p4_naturalness -0.007 [-0.033, +0.020] n.s.; hi p4_speaker_similarity -0.090 [-0.192, +0.011] n.s.; hi p4_pronunciation -0.005 [-0.026, +0.017] n.s.; hi utmos -0.039 [-0.106, +0.028] n.s.; hi sim -0.001 [-0.004, +0.002] n.s.; hi cer -0.004 [-0.021, +0.011] n.s.; ta p4_naturalness -0.078 [-0.107, -0.053] worse; ta p4_speaker_similarity +0.050 [-0.096, +0.184] n.s.; ta p4_pronunciation -0.057 [-0.112, -0.008] worse; ta utmos -0.006 [-0.068, +0.059] n.s.; ta sim -0.003 [-0.006, +0.001] n.s.; ta cer +0.025 [+0.008, +0.041] worse; bho sim -0.002 [-0.004, -0.000] worse; bho cer -0.005 [-0.012, +0.002] n.s.; bho cer_main +0.006 [+0.003, +0.009] worse; bho utmos -0.009 [-0.044, +0.025] n.s.; en sim -0.004 [-0.008, -0.000] worse; en cer +0.002 [-0.001, +0.005] n.s.; en utmos +0.060 [-0.010, +0.129] n.s.
- **R3_c6_conv_long_nogop_25k**: hi p4_naturalness +0.001 [-0.020, +0.022] n.s.; hi p4_speaker_similarity -0.013 [-0.114, +0.084] n.s.; hi p4_pronunciation -0.005 [-0.030, +0.018] n.s.; hi utmos -0.051 [-0.116, +0.012] n.s.; hi sim -0.000 [-0.003, +0.003] n.s.; hi cer +0.000 [-0.016, +0.016] n.s.; ta p4_naturalness +0.003 [-0.022, +0.026] n.s.; ta p4_speaker_similarity +0.034 [-0.055, +0.124] n.s.; ta p4_pronunciation +0.004 [-0.054, +0.058] n.s.; ta utmos -0.033 [-0.109, +0.043] n.s.; ta sim -0.001 [-0.005, +0.002] n.s.; ta cer +0.016 [+0.000, +0.034] worse; bho sim +0.000 [-0.001, +0.002] n.s.; bho cer +0.006 [-0.002, +0.013] n.s.; bho cer_main +0.004 [+0.001, +0.007] worse; bho utmos -0.007 [-0.045, +0.029] n.s.; en sim +0.003 [+0.000, +0.006] better; en cer +0.003 [-0.000, +0.006] n.s.; en utmos +0.016 [-0.049, +0.083] n.s.

## Gold long sentences (normalised text; final inference recipe incl. chunking)

| version | digit recall | all digits heard | CER long set | n |
|---|---|---|---|---|
| R3_c1_conv_25k | 0.904 | 0.799 | 0.618 | 264 / 160 |
| R3_c2_conv_long_25k | 0.919 | 0.845 | 0.616 | 264 / 160 |
| R3_c3_strong_long_25k | 0.908 | 0.826 | 0.620 | 264 / 160 |
| R3_c4_orig_long_25k | 0.901 | 0.848 | 0.618 | 264 / 160 |
| R3_c5_conv_long_base_25k | 0.908 | 0.845 | 0.614 | 264 / 160 |
| R3_c6_conv_long_nogop_25k | 0.907 | 0.826 | 0.632 | 264 / 160 |
| v2_chunks | 0.924 | 0.830 | 0.612 | 264 / 160 |
- R3_c1_conv_25k minus current final (v2), digit_recall (digit set): -0.020 [-0.054, +0.013] (n=264)
- R3_c1_conv_25k minus current final (v2), cer (long set): +0.006 [-0.015, +0.025] (n=160)
- R3_c2_conv_long_25k minus current final (v2), digit_recall (digit set): -0.005 [-0.040, +0.029] (n=264)
- R3_c2_conv_long_25k minus current final (v2), cer (long set): +0.003 [-0.015, +0.023] (n=160)
- R3_c3_strong_long_25k minus current final (v2), digit_recall (digit set): -0.016 [-0.047, +0.018] (n=264)
- R3_c3_strong_long_25k minus current final (v2), cer (long set): +0.008 [-0.012, +0.029] (n=160)
- R3_c4_orig_long_25k minus current final (v2), digit_recall (digit set): -0.023 [-0.056, +0.007] (n=264)
- R3_c4_orig_long_25k minus current final (v2), cer (long set): +0.006 [-0.015, +0.027] (n=160)
- R3_c5_conv_long_base_25k minus current final (v2), digit_recall (digit set): -0.016 [-0.052, +0.019] (n=264)
- R3_c5_conv_long_base_25k minus current final (v2), cer (long set): +0.002 [-0.020, +0.025] (n=160)
- R3_c6_conv_long_nogop_25k minus current final (v2), digit_recall (digit set): -0.018 [-0.048, +0.008] (n=264)
- R3_c6_conv_long_nogop_25k minus current final (v2), cer (long set): +0.019 [+0.001, +0.039] (n=160)
