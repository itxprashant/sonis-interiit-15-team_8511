# Test sentences (the team's Part 3 test sentences: gold / handwritten / hard, and a long English / Bhojpuri set) through the bridged final pipeline

Input = Part 3-normalised text; long texts chunked by the bridge. Whisper-large-v3 CER (PS normalisation; Whisper writes digit strings as numerals, which inflates CER on number-heavy text), spelled-digit recall, WavLM-SV to the enrollment. Unseen dev-set voices. Predicted measures only; no listening test.

Main-ASR CER = indic-transcribe-flex (hi, ta) / indic-transcribe-core (bho) / Whisper (en), long clips cut at silences into <= 28 s pieces for every ASR.

| set | language | system | n | main-ASR CER (n) | Whisper CER | digit recall | WavLM-SV |
|---|---|---|---|---|---|---|---|
| gold | hi | P_G_beta075_g_lf | 878 | 0.337 (878) | 0.444 | 0.971 | 0.976 |
| gold | hi | R3_c1_conv_55k | 878 | 0.334 (878) | 0.447 | 0.933 | 0.977 |
| gold | hi | R3_c2_conv_long_50k | 878 | 0.334 (878) | 0.437 | 0.961 | 0.976 |
| gold | hi | R3_c3_strong_long_50k | 878 | 0.333 (878) | 0.441 | 0.946 | 0.977 |
| gold | hi | R3_c4_orig_long_55k | 878 | 0.333 (878) | 0.442 | 0.957 | 0.976 |
| gold | hi | R3_c5_conv_long_base_50k | 878 | 0.333 (878) | 0.435 | 0.959 | 0.976 |
| gold | hi | R3_c6_conv_long_nogop_55k | 878 | 0.333 (878) | 0.444 | 0.972 | 0.977 |
| gold | ta | P_G_beta075_g_lf | 820 | 0.336 (820) | 0.456 | 0.998 | 0.978 |
| gold | ta | R3_c1_conv_55k | 820 | 0.336 (820) | 0.452 | 0.970 | 0.979 |
| gold | ta | R3_c2_conv_long_50k | 820 | 0.334 (820) | 0.453 | 0.961 | 0.978 |
| gold | ta | R3_c3_strong_long_50k | 820 | 0.334 (820) | 0.446 | 0.971 | 0.978 |
| gold | ta | R3_c4_orig_long_55k | 820 | 0.333 (820) | 0.454 | 0.990 | 0.978 |
| gold | ta | R3_c5_conv_long_base_50k | 820 | 0.335 (820) | 0.450 | 0.974 | 0.978 |
| gold | ta | R3_c6_conv_long_nogop_55k | 820 | 0.334 (820) | 0.452 | 0.962 | 0.979 |
| handwritten | hi | P_G_beta075_g_lf | 200 | 0.239 (200) | 0.462 |  | 0.977 |
| handwritten | hi | R3_c1_conv_55k | 200 | 0.236 (200) | 0.467 |  | 0.977 |
| handwritten | hi | R3_c2_conv_long_50k | 200 | 0.237 (200) | 0.459 |  | 0.977 |
| handwritten | hi | R3_c3_strong_long_50k | 200 | 0.235 (200) | 0.454 |  | 0.977 |
| handwritten | hi | R3_c4_orig_long_55k | 200 | 0.235 (200) | 0.461 |  | 0.976 |
| handwritten | hi | R3_c5_conv_long_base_50k | 200 | 0.235 (200) | 0.457 |  | 0.976 |
| handwritten | hi | R3_c6_conv_long_nogop_55k | 200 | 0.236 (200) | 0.462 |  | 0.977 |
| handwritten | ta | P_G_beta075_g_lf | 200 | 0.227 (200) | 0.486 | 1.000 | 0.978 |
| handwritten | ta | R3_c1_conv_55k | 200 | 0.226 (200) | 0.506 | 1.000 | 0.979 |
| handwritten | ta | R3_c2_conv_long_50k | 200 | 0.224 (200) | 0.486 | 1.000 | 0.979 |
| handwritten | ta | R3_c3_strong_long_50k | 200 | 0.226 (200) | 0.493 | 1.000 | 0.979 |
| handwritten | ta | R3_c4_orig_long_55k | 200 | 0.222 (200) | 0.499 | 0.969 | 0.979 |
| handwritten | ta | R3_c5_conv_long_base_50k | 200 | 0.228 (200) | 0.491 | 1.000 | 0.978 |
| handwritten | ta | R3_c6_conv_long_nogop_55k | 200 | 0.228 (200) | 0.495 | 1.000 | 0.979 |
| hard | hi | P_G_beta075_g_lf | 52 | 0.188 (52) | 0.468 |  | 0.977 |
| hard | hi | R3_c1_conv_55k | 52 | 0.188 (52) | 0.476 |  | 0.979 |
| hard | hi | R3_c2_conv_long_50k | 52 | 0.189 (52) | 0.464 |  | 0.978 |
| hard | hi | R3_c3_strong_long_50k | 52 | 0.187 (52) | 0.468 |  | 0.979 |
| hard | hi | R3_c4_orig_long_55k | 52 | 0.184 (52) | 0.470 |  | 0.976 |
| hard | hi | R3_c5_conv_long_base_50k | 52 | 0.187 (52) | 0.471 |  | 0.978 |
| hard | hi | R3_c6_conv_long_nogop_55k | 52 | 0.187 (52) | 0.473 |  | 0.979 |
| hard | ta | P_G_beta075_g_lf | 52 | 0.174 (52) | 0.484 |  | 0.978 |
| hard | ta | R3_c1_conv_55k | 52 | 0.186 (52) | 0.506 |  | 0.978 |
| hard | ta | R3_c2_conv_long_50k | 52 | 0.177 (52) | 0.488 |  | 0.978 |
| hard | ta | R3_c3_strong_long_50k | 52 | 0.183 (52) | 0.507 |  | 0.977 |
| hard | ta | R3_c4_orig_long_55k | 52 | 0.177 (52) | 0.507 |  | 0.977 |
| hard | ta | R3_c5_conv_long_base_50k | 52 | 0.174 (52) | 0.515 |  | 0.977 |
| hard | ta | R3_c6_conv_long_nogop_55k | 52 | 0.184 (52) | 0.511 |  | 0.978 |
| long_en_bho | bho | P_G_beta075_g_lf | 48 | 0.171 (48) | 0.436 | 1.000 | 0.979 |
| long_en_bho | bho | R3_c1_conv_55k | 48 | 0.172 (48) | 0.459 | 1.000 | 0.979 |
| long_en_bho | bho | R3_c2_conv_long_50k | 48 | 0.170 (48) | 0.436 | 1.000 | 0.979 |
| long_en_bho | bho | R3_c3_strong_long_50k | 48 | 0.172 (48) | 0.430 | 1.000 | 0.979 |
| long_en_bho | bho | R3_c4_orig_long_55k | 48 | 0.170 (48) | 0.445 | 1.000 | 0.978 |
| long_en_bho | bho | R3_c5_conv_long_base_50k | 48 | 0.175 (48) | 0.435 | 1.000 | 0.980 |
| long_en_bho | bho | R3_c6_conv_long_nogop_55k | 48 | 0.170 (48) | 0.453 | 1.000 | 0.978 |
| long_en_bho | en | P_G_beta075_g_lf | 48 | 0.398 (48) | 0.398 | 1.000 | 0.979 |
| long_en_bho | en | R3_c1_conv_55k | 48 | 0.391 (48) | 0.391 | 1.000 | 0.979 |
| long_en_bho | en | R3_c2_conv_long_50k | 48 | 0.386 (48) | 0.386 | 1.000 | 0.980 |
| long_en_bho | en | R3_c3_strong_long_50k | 48 | 0.403 (48) | 0.403 | 1.000 | 0.979 |
| long_en_bho | en | R3_c4_orig_long_55k | 48 | 0.392 (48) | 0.392 | 1.000 | 0.978 |
| long_en_bho | en | R3_c5_conv_long_base_50k | 48 | 0.394 (48) | 0.394 | 0.998 | 0.977 |
| long_en_bho | en | R3_c6_conv_long_nogop_55k | 48 | 0.396 (48) | 0.396 | 1.000 | 0.980 |

## Paired vs P_G_beta075_g_lf (current final; 95% PS bootstrap CI)

- R3_c1_conv_55k, gold hi cer_main: -0.002 [-0.004, -0.001] (n=878)
- R3_c1_conv_55k, gold hi cer: +0.003 [-0.005, +0.011] (n=878)
- R3_c1_conv_55k, gold hi sim: +0.000 [-0.000, +0.001] (n=878)
- R3_c1_conv_55k, gold ta cer_main: -0.000 [-0.001, +0.002] (n=820)
- R3_c1_conv_55k, gold ta cer: -0.004 [-0.017, +0.009] (n=820)
- R3_c1_conv_55k, gold ta sim: +0.001 [+0.000, +0.002] (n=820)
- R3_c1_conv_55k, handwritten hi cer_main: -0.003 [-0.006, +0.000] (n=200)
- R3_c1_conv_55k, handwritten hi cer: +0.004 [-0.006, +0.014] (n=200)
- R3_c1_conv_55k, handwritten hi sim: +0.001 [-0.001, +0.002] (n=200)
- R3_c1_conv_55k, handwritten ta cer_main: -0.001 [-0.005, +0.002] (n=200)
- R3_c1_conv_55k, handwritten ta cer: +0.019 [+0.001, +0.038] (n=200)
- R3_c1_conv_55k, handwritten ta sim: +0.002 [+0.000, +0.003] (n=200)
- R3_c1_conv_55k, hard hi cer_main: -0.000 [-0.004, +0.005] (n=52)
- R3_c1_conv_55k, hard hi cer: +0.007 [-0.004, +0.022] (n=52)
- R3_c1_conv_55k, hard hi sim: +0.002 [-0.000, +0.003] (n=52)
- R3_c1_conv_55k, hard ta cer_main: +0.012 [+0.004, +0.022] (n=52)
- R3_c1_conv_55k, hard ta cer: +0.022 [-0.006, +0.051] (n=52)
- R3_c1_conv_55k, hard ta sim: +0.000 [-0.002, +0.002] (n=52)
- R3_c1_conv_55k, long_en_bho bho cer_main: +0.000 [-0.006, +0.005] (n=48)
- R3_c1_conv_55k, long_en_bho bho cer: +0.023 [+0.001, +0.047] (n=48)
- R3_c1_conv_55k, long_en_bho bho sim: +0.000 [-0.002, +0.002] (n=48)
- R3_c1_conv_55k, long_en_bho en cer_main: -0.007 [-0.023, +0.007] (n=48)
- R3_c1_conv_55k, long_en_bho en cer: -0.007 [-0.022, +0.006] (n=48)
- R3_c1_conv_55k, long_en_bho en sim: +0.001 [-0.001, +0.002] (n=48)
- R3_c2_conv_long_50k, gold hi cer_main: -0.003 [-0.004, -0.001] (n=878)
- R3_c2_conv_long_50k, gold hi cer: -0.007 [-0.017, +0.003] (n=878)
- R3_c2_conv_long_50k, gold hi sim: +0.000 [-0.001, +0.001] (n=878)
- R3_c2_conv_long_50k, gold ta cer_main: -0.002 [-0.003, +0.000] (n=820)
- R3_c2_conv_long_50k, gold ta cer: -0.003 [-0.016, +0.009] (n=820)
- R3_c2_conv_long_50k, gold ta sim: +0.001 [+0.000, +0.001] (n=820)
- R3_c2_conv_long_50k, handwritten hi cer_main: -0.002 [-0.006, +0.001] (n=200)
- R3_c2_conv_long_50k, handwritten hi cer: -0.003 [-0.012, +0.005] (n=200)
- R3_c2_conv_long_50k, handwritten hi sim: +0.000 [-0.001, +0.001] (n=200)
- R3_c2_conv_long_50k, handwritten ta cer_main: -0.004 [-0.008, -0.000] (n=200)
- R3_c2_conv_long_50k, handwritten ta cer: -0.000 [-0.016, +0.015] (n=200)
- R3_c2_conv_long_50k, handwritten ta sim: +0.002 [+0.000, +0.003] (n=200)
- R3_c2_conv_long_50k, hard hi cer_main: +0.001 [-0.004, +0.007] (n=52)
- R3_c2_conv_long_50k, hard hi cer: -0.004 [-0.016, +0.011] (n=52)
- R3_c2_conv_long_50k, hard hi sim: +0.001 [-0.001, +0.003] (n=52)
- R3_c2_conv_long_50k, hard ta cer_main: +0.003 [-0.001, +0.009] (n=52)
- R3_c2_conv_long_50k, hard ta cer: +0.004 [-0.030, +0.041] (n=52)
- R3_c2_conv_long_50k, hard ta sim: -0.000 [-0.002, +0.002] (n=52)
- R3_c2_conv_long_50k, long_en_bho bho cer_main: -0.001 [-0.009, +0.004] (n=48)
- R3_c2_conv_long_50k, long_en_bho bho cer: +0.000 [-0.014, +0.013] (n=48)
- R3_c2_conv_long_50k, long_en_bho bho sim: +0.000 [-0.002, +0.002] (n=48)
- R3_c2_conv_long_50k, long_en_bho en cer_main: -0.012 [-0.029, +0.001] (n=48)
- R3_c2_conv_long_50k, long_en_bho en cer: -0.012 [-0.029, +0.001] (n=48)
- R3_c2_conv_long_50k, long_en_bho en sim: +0.001 [-0.000, +0.003] (n=48)
- R3_c3_strong_long_50k, gold hi cer_main: -0.003 [-0.005, -0.002] (n=878)
- R3_c3_strong_long_50k, gold hi cer: -0.003 [-0.012, +0.006] (n=878)
- R3_c3_strong_long_50k, gold hi sim: +0.000 [-0.000, +0.001] (n=878)
- R3_c3_strong_long_50k, gold ta cer_main: -0.002 [-0.004, -0.000] (n=820)
- R3_c3_strong_long_50k, gold ta cer: -0.010 [-0.022, +0.002] (n=820)
- R3_c3_strong_long_50k, gold ta sim: +0.001 [+0.000, +0.001] (n=820)
- R3_c3_strong_long_50k, handwritten hi cer_main: -0.004 [-0.008, -0.001] (n=200)
- R3_c3_strong_long_50k, handwritten hi cer: -0.009 [-0.018, +0.001] (n=200)
- R3_c3_strong_long_50k, handwritten hi sim: +0.000 [-0.001, +0.001] (n=200)
- R3_c3_strong_long_50k, handwritten ta cer_main: -0.001 [-0.005, +0.003] (n=200)
- R3_c3_strong_long_50k, handwritten ta cer: +0.007 [-0.012, +0.026] (n=200)
- R3_c3_strong_long_50k, handwritten ta sim: +0.001 [-0.001, +0.002] (n=200)
- R3_c3_strong_long_50k, hard hi cer_main: -0.001 [-0.005, +0.003] (n=52)
- R3_c3_strong_long_50k, hard hi cer: -0.000 [-0.012, +0.014] (n=52)
- R3_c3_strong_long_50k, hard hi sim: +0.001 [-0.001, +0.003] (n=52)
- R3_c3_strong_long_50k, hard ta cer_main: +0.009 [+0.000, +0.021] (n=52)
- R3_c3_strong_long_50k, hard ta cer: +0.023 [-0.008, +0.055] (n=52)
- R3_c3_strong_long_50k, hard ta sim: -0.001 [-0.003, +0.001] (n=52)
- R3_c3_strong_long_50k, long_en_bho bho cer_main: +0.001 [-0.008, +0.006] (n=48)
- R3_c3_strong_long_50k, long_en_bho bho cer: -0.005 [-0.024, +0.010] (n=48)
- R3_c3_strong_long_50k, long_en_bho bho sim: -0.000 [-0.003, +0.003] (n=48)
- R3_c3_strong_long_50k, long_en_bho en cer_main: +0.005 [-0.014, +0.025] (n=48)
- R3_c3_strong_long_50k, long_en_bho en cer: +0.005 [-0.014, +0.023] (n=48)
- R3_c3_strong_long_50k, long_en_bho en sim: +0.001 [-0.001, +0.003] (n=48)
- R3_c4_orig_long_55k, gold hi cer_main: -0.003 [-0.005, -0.002] (n=878)
- R3_c4_orig_long_55k, gold hi cer: -0.002 [-0.011, +0.007] (n=878)
- R3_c4_orig_long_55k, gold hi sim: +0.000 [-0.001, +0.001] (n=878)
- R3_c4_orig_long_55k, gold ta cer_main: -0.003 [-0.004, -0.001] (n=820)
- R3_c4_orig_long_55k, gold ta cer: -0.002 [-0.015, +0.011] (n=820)
- R3_c4_orig_long_55k, gold ta sim: +0.000 [-0.000, +0.001] (n=820)
- R3_c4_orig_long_55k, handwritten hi cer_main: -0.004 [-0.007, -0.001] (n=200)
- R3_c4_orig_long_55k, handwritten hi cer: -0.001 [-0.010, +0.009] (n=200)
- R3_c4_orig_long_55k, handwritten hi sim: -0.000 [-0.002, +0.001] (n=200)
- R3_c4_orig_long_55k, handwritten ta cer_main: -0.006 [-0.009, -0.002] (n=200)
- R3_c4_orig_long_55k, handwritten ta cer: +0.013 [-0.006, +0.031] (n=200)
- R3_c4_orig_long_55k, handwritten ta sim: +0.001 [+0.000, +0.003] (n=200)
- R3_c4_orig_long_55k, hard hi cer_main: -0.004 [-0.009, -0.000] (n=52)
- R3_c4_orig_long_55k, hard hi cer: +0.002 [-0.009, +0.017] (n=52)
- R3_c4_orig_long_55k, hard hi sim: -0.001 [-0.004, +0.001] (n=52)
- R3_c4_orig_long_55k, hard ta cer_main: +0.004 [-0.002, +0.012] (n=52)
- R3_c4_orig_long_55k, hard ta cer: +0.023 [-0.010, +0.055] (n=52)
- R3_c4_orig_long_55k, hard ta sim: -0.000 [-0.002, +0.002] (n=52)
- R3_c4_orig_long_55k, long_en_bho bho cer_main: -0.001 [-0.008, +0.004] (n=48)
- R3_c4_orig_long_55k, long_en_bho bho cer: +0.009 [-0.004, +0.024] (n=48)
- R3_c4_orig_long_55k, long_en_bho bho sim: -0.001 [-0.003, +0.001] (n=48)
- R3_c4_orig_long_55k, long_en_bho en cer_main: -0.006 [-0.027, +0.012] (n=48)
- R3_c4_orig_long_55k, long_en_bho en cer: -0.006 [-0.026, +0.015] (n=48)
- R3_c4_orig_long_55k, long_en_bho en sim: -0.000 [-0.002, +0.002] (n=48)
- R3_c5_conv_long_base_50k, gold hi cer_main: -0.003 [-0.005, -0.002] (n=878)
- R3_c5_conv_long_base_50k, gold hi cer: -0.009 [-0.020, +0.000] (n=878)
- R3_c5_conv_long_base_50k, gold hi sim: -0.000 [-0.001, +0.000] (n=878)
- R3_c5_conv_long_base_50k, gold ta cer_main: -0.001 [-0.003, +0.001] (n=820)
- R3_c5_conv_long_base_50k, gold ta cer: -0.006 [-0.018, +0.006] (n=820)
- R3_c5_conv_long_base_50k, gold ta sim: +0.001 [-0.000, +0.001] (n=820)
- R3_c5_conv_long_base_50k, handwritten hi cer_main: -0.003 [-0.007, -0.000] (n=200)
- R3_c5_conv_long_base_50k, handwritten hi cer: -0.006 [-0.016, +0.005] (n=200)
- R3_c5_conv_long_base_50k, handwritten hi sim: -0.000 [-0.001, +0.001] (n=200)
- R3_c5_conv_long_base_50k, handwritten ta cer_main: +0.001 [-0.005, +0.007] (n=200)
- R3_c5_conv_long_base_50k, handwritten ta cer: +0.005 [-0.011, +0.021] (n=200)
- R3_c5_conv_long_base_50k, handwritten ta sim: -0.000 [-0.001, +0.001] (n=200)
- R3_c5_conv_long_base_50k, hard hi cer_main: -0.001 [-0.007, +0.005] (n=52)
- R3_c5_conv_long_base_50k, hard hi cer: +0.002 [-0.014, +0.018] (n=52)
- R3_c5_conv_long_base_50k, hard hi sim: +0.000 [-0.002, +0.002] (n=52)
- R3_c5_conv_long_base_50k, hard ta cer_main: +0.001 [-0.002, +0.004] (n=52)
- R3_c5_conv_long_base_50k, hard ta cer: +0.031 [-0.003, +0.068] (n=52)
- R3_c5_conv_long_base_50k, hard ta sim: -0.000 [-0.003, +0.002] (n=52)
- R3_c5_conv_long_base_50k, long_en_bho bho cer_main: +0.004 [-0.004, +0.012] (n=48)
- R3_c5_conv_long_base_50k, long_en_bho bho cer: -0.001 [-0.020, +0.014] (n=48)
- R3_c5_conv_long_base_50k, long_en_bho bho sim: +0.002 [-0.001, +0.004] (n=48)
- R3_c5_conv_long_base_50k, long_en_bho en cer_main: -0.004 [-0.025, +0.015] (n=48)
- R3_c5_conv_long_base_50k, long_en_bho en cer: -0.004 [-0.026, +0.013] (n=48)
- R3_c5_conv_long_base_50k, long_en_bho en sim: -0.002 [-0.004, +0.000] (n=48)
- R3_c6_conv_long_nogop_55k, gold hi cer_main: -0.003 [-0.005, -0.001] (n=878)
- R3_c6_conv_long_nogop_55k, gold hi cer: -0.000 [-0.009, +0.009] (n=878)
- R3_c6_conv_long_nogop_55k, gold hi sim: +0.001 [+0.000, +0.002] (n=878)
- R3_c6_conv_long_nogop_55k, gold ta cer_main: -0.002 [-0.003, -0.000] (n=820)
- R3_c6_conv_long_nogop_55k, gold ta cer: -0.005 [-0.018, +0.009] (n=820)
- R3_c6_conv_long_nogop_55k, gold ta sim: +0.001 [+0.001, +0.002] (n=820)
- R3_c6_conv_long_nogop_55k, handwritten hi cer_main: -0.003 [-0.007, -0.000] (n=200)
- R3_c6_conv_long_nogop_55k, handwritten hi cer: +0.000 [-0.011, +0.011] (n=200)
- R3_c6_conv_long_nogop_55k, handwritten hi sim: +0.001 [-0.000, +0.002] (n=200)
- R3_c6_conv_long_nogop_55k, handwritten ta cer_main: +0.000 [-0.003, +0.004] (n=200)
- R3_c6_conv_long_nogop_55k, handwritten ta cer: +0.009 [-0.011, +0.029] (n=200)
- R3_c6_conv_long_nogop_55k, handwritten ta sim: +0.001 [+0.000, +0.002] (n=200)
- R3_c6_conv_long_nogop_55k, hard hi cer_main: -0.001 [-0.004, +0.002] (n=52)
- R3_c6_conv_long_nogop_55k, hard hi cer: +0.005 [-0.009, +0.022] (n=52)
- R3_c6_conv_long_nogop_55k, hard hi sim: +0.002 [-0.001, +0.004] (n=52)
- R3_c6_conv_long_nogop_55k, hard ta cer_main: +0.011 [+0.002, +0.022] (n=52)
- R3_c6_conv_long_nogop_55k, hard ta cer: +0.027 [-0.007, +0.065] (n=52)
- R3_c6_conv_long_nogop_55k, hard ta sim: +0.001 [-0.001, +0.003] (n=52)
- R3_c6_conv_long_nogop_55k, long_en_bho bho cer_main: -0.001 [-0.007, +0.004] (n=48)
- R3_c6_conv_long_nogop_55k, long_en_bho bho cer: +0.017 [+0.006, +0.031] (n=48)
- R3_c6_conv_long_nogop_55k, long_en_bho bho sim: -0.001 [-0.003, +0.001] (n=48)
- R3_c6_conv_long_nogop_55k, long_en_bho en cer_main: -0.002 [-0.021, +0.014] (n=48)
- R3_c6_conv_long_nogop_55k, long_en_bho en cer: -0.002 [-0.019, +0.014] (n=48)
- R3_c6_conv_long_nogop_55k, long_en_bho en sim: +0.001 [-0.000, +0.003] (n=48)
