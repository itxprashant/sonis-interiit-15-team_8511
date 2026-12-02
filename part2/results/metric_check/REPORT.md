# results/metric_check — why the speaker and naturalness measures favour zero-shot (2026-12-02)

The pronunciation (`pron`) rows of this control were scored with the Part 4 evaluator before its final pronunciation update; section 3 (`results/part4/`) uses the final one (Hindi final - zero-shot there: +0.013 [+0.001, +0.026]).

Final system = after the prompt-text fix (`final_submitted` / `final_promptfix`); zero-shot = the frozen baseline command's audio (`zero_shot_submitted`, `zero_shot` in results/part4); `zero_shot_denoised` = zero-shot's outputs passed through our DeepFilterNet step; `final_e10d5` = enrollee part <= 10 s + donor part <= 5 s (360 hi/ta/en items; rejected by listening); `final_v2` = the final before the prompt-text fix. All automatic measures; paired differences, simple bootstrap 95 % CI over items (2,000 replicates, seed 0). Conclusions: `../../experiments/30_metric_check_and_prompt_split/RESULTS.md`.

## Gap to zero-shot: where it comes from (prompt-fix v4b run)

Prompts found for 720 of 720 items; voices by prompt: joined 36, enrollment_part_only 12

## 1. PS measures: final - zero_shot_submitted, by prompt type (all target languages)

| measure | joined prompt | enrollment part only |
|---|---|---|
| sim | -0.0085 [-0.0102, -0.0067] (n=540) | -0.0077 [-0.0118, -0.0038] (n=180) |
| ecapa | -0.0536 [-0.0594, -0.0478] (n=540) | -0.0573 [-0.0655, -0.0487] (n=180) |
| sim_den | -0.0051 [-0.0069, -0.0033] (n=540) | -0.0011 [-0.0045, +0.0025] (n=180) |
| ecapa_den | -0.0169 [-0.0228, -0.0109] (n=540) | -0.0234 [-0.0325, -0.0145] (n=180) |
| cer | -0.0212 [-0.0290, -0.0130] (n=540) | -0.0103 [-0.0206, +0.0003] (n=180) |
| utmos | -0.0050 [-0.0446, +0.0342] (n=540) | +0.1904 [+0.1131, +0.2703] (n=180) |

Same, Hindi + Tamil + English targets only (no Bhojpuri):

| measure | joined prompt | enrollment part only |
|---|---|---|
| sim | -0.0108 [-0.0136, -0.0081] (n=270) | -0.0100 [-0.0164, -0.0033] (n=90) |
| ecapa | -0.0626 [-0.0710, -0.0541] (n=270) | -0.0561 [-0.0667, -0.0447] (n=90) |
| sim_den | -0.0067 [-0.0096, -0.0042] (n=270) | -0.0023 [-0.0079, +0.0031] (n=90) |
| ecapa_den | -0.0211 [-0.0291, -0.0126] (n=270) | -0.0311 [-0.0405, -0.0217] (n=90) |
| cer | -0.0115 [-0.0235, +0.0001] (n=270) | -0.0111 [-0.0251, +0.0031] (n=90) |
| utmos | +0.0650 [+0.0057, +0.1291] (n=270) | +0.0498 [-0.0392, +0.1430] (n=90) |

Per voice (48 voices): Spearman correlation of the speaker gap with the donor part's share of the prompt duration: sim -0.07, ecapa -0.10, ecapa_den -0.10

## 2. Per enrollee: speaker gap vs how much the denoiser changed the enrollment

| enrollee | ECAPA original vs denoised enrollment | gap WavLM-SV | gap ECAPA | gap ECAPA vs denoised |
|---|---|---|---|---|
| en_m_4976900343 | 0.793 | -0.0181 | -0.0638 | +0.0237 |
| ta_f_7500368723 | 0.911 | -0.0070 | -0.0480 | +0.0581 |
| hi_m_HSA_111805 | 0.950 | -0.0266 | -0.0405 | -0.0043 |
| ta_f_7600313215 | 0.954 | -0.0195 | -0.0600 | -0.0133 |
| hi_f_RANA_94119 | 0.957 | -0.0124 | -0.0968 | -0.0149 |
| ta_m_5030592953 | 0.973 | -0.0050 | +0.0095 | +0.0221 |
| en_f_4976888866 | 0.974 | -0.0097 | -0.1016 | -0.0614 |
| hi_f__Soni92100 | 0.982 | +0.0043 | -0.0684 | -0.0694 |
| ta_m_5600330365 | 0.987 | +0.0082 | -0.0597 | -0.0403 |
| en_f_4976901105 | 0.995 | -0.0009 | -0.0317 | -0.0344 |
| en_m_4976884470 | 0.998 | -0.0114 | -0.0751 | -0.0738 |
| hi_m_TTE_108026 | 0.998 | -0.0013 | -0.0185 | -0.0142 |

Spearman over enrollees, denoiser self-similarity vs gap: sim +0.63, ecapa +0.10, ecapa_den -0.73

## 3. Part 4 measures (Hindi, Tamil): system - zero_shot_submitted, paired

**final_promptfix** (240 items)

| measure | hi | ta |
|---|---|---|
| nat_e31_raw | -0.0320 [-0.0525, -0.0109] (n=120) | -0.0847 [-0.1199, -0.0495] (n=120) |
| nat_e52 | -0.2297 [-0.2783, -0.1814] (n=120) | -0.1137 [-0.1492, -0.0799] (n=120) |
| spk_campp_ecapa | -0.6828 [-0.8494, -0.5216] (n=120) | -0.6901 [-0.8696, -0.5136] (n=120) |
| base_nat_utmos | +0.1941 [+0.1216, +0.2722] (n=120) | +0.2219 [+0.1568, +0.2880] (n=120) |
| base_spk_wavlm_sv | -0.0087 [-0.0139, -0.0038] (n=120) | -0.0097 [-0.0135, -0.0056] (n=120) |
| pron | +0.0156 [-0.0095, +0.0422] (n=120) | +0.0512 [+0.0051, +0.1021] (n=120) |
| base_pron_icgop | +0.0088 [-0.0035, +0.0228] (n=120) | +0.0041 [+0.0020, +0.0065] (n=120) |

**voice_gain_baseline_promptfix** (240 items; the voice-gain adapter before it got its own GOP recogniser, not the shipped one: the shipped baseline is in `results/part4/`)

| measure | hi | ta |
|---|---|---|
| nat_e31_raw | -0.0661 [-0.0887, -0.0439] (n=120) | -0.1167 [-0.1498, -0.0835] (n=120) |
| nat_e52 | -0.2560 [-0.3071, -0.2078] (n=120) | -0.1469 [-0.1839, -0.1134] (n=120) |
| spk_campp_ecapa | -0.6779 [-0.8459, -0.5222] (n=120) | -0.5777 [-0.7455, -0.4198] (n=120) |
| base_nat_utmos | +0.1791 [+0.1067, +0.2591] (n=120) | +0.1748 [+0.1148, +0.2391] (n=120) |
| base_spk_wavlm_sv | -0.0078 [-0.0127, -0.0027] (n=120) | -0.0098 [-0.0151, -0.0052] (n=120) |
| pron | +0.0097 [-0.0184, +0.0376] (n=120) | +0.0470 [+0.0014, +0.0946] (n=120) |
| base_pron_icgop | +0.0076 [-0.0056, +0.0219] (n=120) | +0.0033 [+0.0004, +0.0063] (n=120) |

**final_v2** (240 items)

| measure | hi | ta |
|---|---|---|
| nat_e31_raw | -0.0591 [-0.0806, -0.0373] (n=120) | -0.1227 [-0.1613, -0.0819] (n=120) |
| nat_e52 | -0.2465 [-0.2953, -0.1972] (n=120) | -0.1522 [-0.1915, -0.1112] (n=120) |
| spk_campp_ecapa | -0.6439 [-0.7925, -0.4908] (n=120) | -0.9364 [-1.1373, -0.7468] (n=120) |
| base_nat_utmos | +0.1759 [+0.1030, +0.2486] (n=120) | +0.1430 [+0.0726, +0.2140] (n=120) |
| base_spk_wavlm_sv | -0.0077 [-0.0116, -0.0037] (n=120) | -0.0107 [-0.0159, -0.0055] (n=120) |
| pron | +0.0132 [-0.0200, +0.0465] (n=120) | +0.0150 [-0.0409, +0.0708] (n=120) |
| base_pron_icgop | +0.0134 [+0.0042, +0.0261] (n=120) | -0.0263 [-0.0481, -0.0078] (n=120) |

Part 4, final_promptfix - zero_shot_submitted, by prompt type (hi + ta):

| measure | joined prompt | enrollment part only |
|---|---|---|
| nat_e31_raw | -0.0746 [-0.0993, -0.0506] (n=190) | +0.0034 [-0.0383, +0.0458] (n=50) |
| nat_e52 | -0.1473 [-0.1767, -0.1194] (n=190) | -0.2647 [-0.3561, -0.1763] (n=50) |
| spk_campp_ecapa | -0.6887 [-0.8331, -0.5521] (n=190) | -0.6778 [-0.9222, -0.4445] (n=50) |
| base_nat_utmos | +0.2232 [+0.1669, +0.2840] (n=190) | +0.1504 [+0.0722, +0.2297] (n=50) |
| base_spk_wavlm_sv | -0.0107 [-0.0143, -0.0073] (n=190) | -0.0034 [-0.0118, +0.0054] (n=50) |
| pron | +0.0359 [+0.0027, +0.0705] (n=190) | +0.0241 [-0.0156, +0.0688] (n=50) |
| base_pron_icgop | +0.0094 [+0.0038, +0.0172] (n=190) | -0.0046 [-0.0254, +0.0077] (n=50) |

## Candidates: prompt split e10d5, and the naturalness metric

## A. Prompt split e10d5 (PS measures, 360 hi/ta/en items)

n = 360 items. Columns: paired difference, 95 % CI; ** = CI excludes 0.

| measure | e10d5 - current final | e10d5 - zero-shot | current final - zero-shot |
|---|---|---|---|
| WavLM-SV (PS) vs original | +0.0041 [+0.0019, +0.0063] **+** | -0.0065 [-0.0088, -0.0042] **-** | -0.0106 [-0.0133, -0.0080] **-** |
| ECAPA vs original | +0.0136 [+0.0077, +0.0192] **+** | -0.0473 [-0.0539, -0.0407] **-** | -0.0610 [-0.0678, -0.0543] **-** |
| WavLM-SV vs denoised enrollment | +0.0032 [+0.0012, +0.0052] **+** | -0.0024 [-0.0046, -0.0003] **-** | -0.0056 [-0.0080, -0.0032] **-** |
| ECAPA vs denoised enrollment | +0.0121 [+0.0067, +0.0175] **+** | -0.0115 [-0.0182, -0.0046] **-** | -0.0236 [-0.0300, -0.0170] **-** |
| Whisper CER (PS; lower = better) | +0.0019 [-0.0070, +0.0107] | -0.0095 [-0.0198, +0.0007] | -0.0114 [-0.0209, -0.0018] **-** |
| UTMOSv2 | +0.0121 [-0.0248, +0.0506] | +0.0733 [+0.0249, +0.1206] **+** | +0.0612 [+0.0100, +0.1103] **+** |

- hi: ECAPA e10d5 - final +0.0181 [+0.0071, +0.0286] **+**; CER e10d5 - final +0.0096 [-0.0129, +0.0316]
- ta: ECAPA e10d5 - final +0.0067 [-0.0036, +0.0172]; CER e10d5 - final -0.0026 [-0.0149, +0.0096]
- en: ECAPA e10d5 - final +0.0161 [+0.0072, +0.0249] **+**; CER e10d5 - final -0.0014 [-0.0051, +0.0018]

## B. Metric check: zero-shot denoised - zero-shot as is (PS measures, 720 items)

| measure | zero-shot denoised - zero-shot | (for scale) current final - zero-shot |
|---|---|---|
| WavLM-SV (PS) vs original | -0.0028 [-0.0035, -0.0021] **-** | -0.0083 [-0.0100, -0.0065] **-** |
| ECAPA vs original | -0.0142 [-0.0162, -0.0121] **-** | -0.0546 [-0.0596, -0.0499] **-** |
| WavLM-SV vs denoised enrollment | +0.0002 [-0.0005, +0.0008] | -0.0041 [-0.0056, -0.0025] **-** |
| ECAPA vs denoised enrollment | +0.0090 [+0.0066, +0.0112] **+** | -0.0185 [-0.0233, -0.0134] **-** |
| Whisper CER (PS; lower = better) | +0.0055 [+0.0014, +0.0097] **+** | -0.0185 [-0.0251, -0.0119] **-** |
| UTMOSv2 | +0.1144 [+0.0974, +0.1317] **+** | +0.0438 [+0.0081, +0.0790] **+** |

## A + B on the Part 4 measures (Hindi / Tamil items): system - zero_shot_submitted

**final_promptfix** (240 items)

| measure | hi | ta |
|---|---|---|
| nat_e31_raw | -0.0320 [-0.0526, -0.0119] **-** | -0.0847 [-0.1216, -0.0490] **-** |
| nat_e52 | -0.2297 [-0.2783, -0.1833] **-** | -0.1137 [-0.1483, -0.0780] **-** |
| base_nat_utmos | +0.1941 [+0.1233, +0.2700] **+** | +0.2219 [+0.1584, +0.2867] **+** |
| spk_campp_ecapa | -0.6828 [-0.8610, -0.5144] **-** | -0.6901 [-0.8732, -0.5092] **-** |
| base_spk_wavlm_sv | -0.0087 [-0.0140, -0.0037] **-** | -0.0097 [-0.0137, -0.0055] **-** |
| pron | +0.0156 [-0.0088, +0.0422] | +0.0512 [+0.0027, +0.0999] **+** |
| base_pron_icgop | +0.0088 [-0.0040, +0.0231] | +0.0041 [+0.0020, +0.0065] **+** |

**final_e10d5** (240 items)

| measure | hi | ta |
|---|---|---|
| nat_e31_raw | -0.0262 [-0.0496, -0.0033] **-** | -0.0625 [-0.0977, -0.0263] **-** |
| nat_e52 | -0.2115 [-0.2585, -0.1667] **-** | -0.1008 [-0.1344, -0.0668] **-** |
| base_nat_utmos | +0.1759 [+0.1139, +0.2458] **+** | +0.1387 [+0.0800, +0.2003] **+** |
| spk_campp_ecapa | -0.4301 [-0.5734, -0.2878] **-** | -0.5925 [-0.7771, -0.4095] **-** |
| base_spk_wavlm_sv | -0.0046 [-0.0086, -0.0005] **-** | -0.0054 [-0.0095, -0.0014] **-** |
| pron | +0.0120 [-0.0175, +0.0432] | +0.0478 [+0.0036, +0.0909] **+** |
| base_pron_icgop | +0.0055 [-0.0051, +0.0168] | +0.0040 [+0.0018, +0.0065] **+** |

**zero_shot_denoised** (240 items)

| measure | hi | ta |
|---|---|---|
| nat_e31_raw | -0.0474 [-0.0609, -0.0345] **-** | -0.1281 [-0.1529, -0.1047] **-** |
| nat_e52 | -0.1454 [-0.1844, -0.1071] **-** | -0.1348 [-0.1594, -0.1105] **-** |
| base_nat_utmos | +0.0583 [+0.0320, +0.0872] **+** | +0.0888 [+0.0659, +0.1122] **+** |
| spk_campp_ecapa | -0.0989 [-0.1726, -0.0290] **-** | -0.1953 [-0.2864, -0.1035] **-** |
| base_spk_wavlm_sv | -0.0028 [-0.0049, -0.0007] **-** | -0.0048 [-0.0068, -0.0030] **-** |
| pron | -0.0074 [-0.0174, +0.0019] | -0.0015 [-0.0139, +0.0118] |
| base_pron_icgop | -0.0006 [-0.0019, +0.0006] | -0.0010 [-0.0026, +0.0002] |

## C. Naturalness variants: system - zero_shot_submitted (same clips)

e31_raw = frozen headline; e31_beta0 = Hindi anchor weight 0 (Tamil identical by construction); e10b_anc0 = clean-anchor sibling; blend_w = w * z(e31_raw) + (1 - w) * z(UTMOS22), z-scored per language over all clips here.

| system | lang | nat_e31_raw | e31_beta0 | e10b_anc0 | base_nat_utmos | blend_0.75 | blend_0.5 | blend_0.25 |
|---|---|---|---|---|---|---|---|---|
| final_promptfix | hi | -0.0320 [-0.0520, -0.0111] **-** | -0.0295 [-0.0504, -0.0088] **-** | -0.0210 [-0.0394, -0.0022] **-** | +0.1941 [+0.1192, +0.2657] **+** | -0.0742 [-0.1873, +0.0454] | +0.0860 [-0.0100, +0.1875] | +0.2461 [+0.1324, +0.3601] **+** |
| final_promptfix | ta | -0.0847 [-0.1192, -0.0482] **-** | -0.0847 [-0.1200, -0.0493] **-** | -0.1355 [-0.1697, -0.0976] **-** | +0.2219 [+0.1606, +0.2858] **+** | -0.1255 [-0.2437, -0.0161] **-** | +0.0869 [-0.0137, +0.1837] | +0.2994 [+0.1844, +0.4133] **+** |
| final_e10d5 | hi | -0.0262 [-0.0502, -0.0026] **-** | -0.0222 [-0.0450, +0.0019] | -0.0296 [-0.0525, -0.0066] **-** | +0.1759 [+0.1085, +0.2464] **+** | -0.0522 [-0.1869, +0.0851] | +0.0880 [-0.0192, +0.1981] | +0.2281 [+0.1174, +0.3365] **+** |
| final_e10d5 | ta | -0.0625 [-0.0971, -0.0256] **-** | -0.0625 [-0.0979, -0.0270] **-** | -0.1167 [-0.1520, -0.0800] **-** | +0.1387 [+0.0787, +0.1997] **+** | -0.1069 [-0.2191, -0.0006] **-** | +0.0354 [-0.0627, +0.1318] | +0.1776 [+0.0671, +0.2874] **+** |
| zero_shot_denoised | hi | -0.0474 [-0.0610, -0.0346] **-** | -0.0455 [-0.0586, -0.0324] **-** | -0.0288 [-0.0400, -0.0183] **-** | +0.0583 [+0.0322, +0.0863] **+** | -0.2302 [-0.3014, -0.1635] **-** | -0.1127 [-0.1611, -0.0656] **-** | +0.0047 [-0.0357, +0.0492] |
| zero_shot_denoised | ta | -0.1281 [-0.1535, -0.1045] **-** | -0.1281 [-0.1520, -0.1030] **-** | -0.1678 [-0.1960, -0.1420] **-** | +0.0888 [+0.0664, +0.1147] **+** | -0.3319 [-0.4019, -0.2633] **-** | -0.1530 [-0.2005, -0.1049] **-** | +0.0259 [-0.0136, +0.0665] |
| final_v2 | hi | -0.0591 [-0.0811, -0.0380] **-** | -0.0545 [-0.0767, -0.0332] **-** | -0.0573 [-0.0784, -0.0372] **-** | +0.1759 [+0.1027, +0.2527] **+** | -0.2331 [-0.3528, -0.1143] **-** | -0.0327 [-0.1373, +0.0690] | +0.1678 [+0.0556, +0.2885] **+** |
| final_v2 | ta | -0.1227 [-0.1638, -0.0814] **-** | -0.1227 [-0.1624, -0.0814] **-** | -0.1512 [-0.1930, -0.1114] **-** | +0.1430 [+0.0713, +0.2182] **+** | -0.2845 [-0.4255, -0.1512] **-** | -0.0797 [-0.2113, +0.0436] | +0.1251 [-0.0108, +0.2649] |

A variant that removes the noise preference should rate zero_shot_denoised close to zero-shot (row "zero_shot_denoised" near 0); if it still drops, the variant still rewards noise.


## Noise-matched control: final system vs zero-shot with its recording noise removed

`zero_shot_denoised` = the zero-shot baseline's own outputs passed through the same DeepFilterNet 3 step as our enrollments (same words, voice and prosody; only the recording noise removed). Paired differences over the same items, simple bootstrap 95 % CI (2,000 replicates, seed 0); **bold** = significantly better for the first system, *italic* = significantly worse, plain = n.s. Speaker measures compare with the ORIGINAL enrollment unless the row says denoised.

| measure | lang | final - zero-shot | denoised zero-shot - zero-shot | final - denoised zero-shot | n |
|---|---|---|---|---|---|
| WavLM-SV vs original enrollment (PS) | hi | *-0.0078 [-0.0130, -0.0027]* | *-0.0024 [-0.0042, -0.0007]* | *-0.0054 [-0.0104, -0.0005]* | 120 |
| WavLM-SV vs original enrollment (PS) | ta | *-0.0109 [-0.0150, -0.0067]* | *-0.0043 [-0.0065, -0.0024]* | *-0.0066 [-0.0107, -0.0026]* | 120 |
| WavLM-SV vs original enrollment (PS) | en | *-0.0130 [-0.0177, -0.0084]* | -0.0010 [-0.0027, +0.0005] | *-0.0120 [-0.0168, -0.0075]* | 120 |
| WavLM-SV vs original enrollment (PS) | bho | *-0.0060 [-0.0081, -0.0041]* | *-0.0030 [-0.0039, -0.0022]* | *-0.0030 [-0.0050, -0.0008]* | 360 |
| WavLM-SV vs original enrollment (PS) | all | *-0.0083 [-0.0100, -0.0066]* | *-0.0028 [-0.0035, -0.0021]* | *-0.0055 [-0.0072, -0.0038]* | 720 |
| ECAPA vs original enrollment | hi | *-0.0525 [-0.0643, -0.0406]* | *-0.0087 [-0.0137, -0.0039]* | *-0.0438 [-0.0555, -0.0319]* | 120 |
| ECAPA vs original enrollment | ta | *-0.0657 [-0.0787, -0.0528]* | *-0.0201 [-0.0271, -0.0139]* | *-0.0456 [-0.0600, -0.0308]* | 120 |
| ECAPA vs original enrollment | en | *-0.0647 [-0.0751, -0.0547]* | *-0.0113 [-0.0153, -0.0071]* | *-0.0535 [-0.0633, -0.0436]* | 120 |
| ECAPA vs original enrollment | bho | *-0.0481 [-0.0548, -0.0412]* | *-0.0150 [-0.0178, -0.0123]* | *-0.0331 [-0.0400, -0.0262]* | 360 |
| ECAPA vs original enrollment | all | *-0.0546 [-0.0595, -0.0495]* | *-0.0142 [-0.0163, -0.0122]* | *-0.0404 [-0.0450, -0.0357]* | 720 |
| WavLM-SV vs denoised enrollment | hi | -0.0041 [-0.0089, +0.0007] | +0.0004 [-0.0012, +0.0019] | -0.0045 [-0.0096, +0.0001] | 120 |
| WavLM-SV vs denoised enrollment | ta | *-0.0054 [-0.0092, -0.0014]* | -0.0009 [-0.0024, +0.0005] | *-0.0045 [-0.0083, -0.0009]* | 120 |
| WavLM-SV vs denoised enrollment | en | *-0.0074 [-0.0112, -0.0038]* | +0.0007 [-0.0008, +0.0021] | *-0.0081 [-0.0121, -0.0043]* | 120 |
| WavLM-SV vs denoised enrollment | bho | *-0.0025 [-0.0045, -0.0005]* | +0.0002 [-0.0006, +0.0011] | *-0.0027 [-0.0050, -0.0005]* | 360 |
| WavLM-SV vs denoised enrollment | all | *-0.0041 [-0.0056, -0.0024]* | +0.0002 [-0.0005, +0.0008] | *-0.0042 [-0.0058, -0.0026]* | 720 |
| ECAPA vs denoised enrollment | hi | *-0.0187 [-0.0311, -0.0061]* | **+0.0103 [+0.0058, +0.0153]** | *-0.0290 [-0.0404, -0.0172]* | 120 |
| ECAPA vs denoised enrollment | ta | *-0.0246 [-0.0360, -0.0132]* | **+0.0071 [+0.0005, +0.0139]** | *-0.0317 [-0.0441, -0.0194]* | 120 |
| ECAPA vs denoised enrollment | en | *-0.0276 [-0.0373, -0.0170]* | **+0.0082 [+0.0038, +0.0131]** | *-0.0357 [-0.0461, -0.0261]* | 120 |
| ECAPA vs denoised enrollment | bho | *-0.0134 [-0.0206, -0.0065]* | **+0.0094 [+0.0065, +0.0125]** | *-0.0228 [-0.0292, -0.0165]* | 360 |
| ECAPA vs denoised enrollment | all | *-0.0185 [-0.0236, -0.0134]* | **+0.0090 [+0.0067, +0.0113]** | *-0.0275 [-0.0323, -0.0226]* | 720 |
| Whisper-large-v3 CER (PS) | hi | **-0.0235 [-0.0404, -0.0074]** | +0.0084 [-0.0044, +0.0216] | **-0.0319 [-0.0480, -0.0150]** | 120 |
| Whisper-large-v3 CER (PS) | ta | -0.0046 [-0.0260, +0.0171] | *+0.0185 [+0.0048, +0.0339]* | **-0.0231 [-0.0436, -0.0033]** | 120 |
| Whisper-large-v3 CER (PS) | en | -0.0061 [-0.0125, +0.0000] | +0.0018 [-0.0014, +0.0064] | **-0.0079 [-0.0148, -0.0012]** | 120 |
| Whisper-large-v3 CER (PS) | bho | **-0.0256 [-0.0349, -0.0171]** | +0.0013 [-0.0039, +0.0064] | **-0.0269 [-0.0361, -0.0173]** | 360 |
| Whisper-large-v3 CER (PS) | all | **-0.0185 [-0.0249, -0.0118]** | *+0.0055 [+0.0012, +0.0097]* | **-0.0239 [-0.0303, -0.0178]** | 720 |
| UTMOSv2 (predicted MOS) | hi | +0.0702 [-0.0207, +0.1647] | **+0.0841 [+0.0450, +0.1283]** | -0.0139 [-0.0954, +0.0699] | 120 |
| UTMOSv2 (predicted MOS) | ta | +0.0499 [-0.0323, +0.1359] | **+0.1189 [+0.0803, +0.1612]** | -0.0690 [-0.1546, +0.0157] | 120 |
| UTMOSv2 (predicted MOS) | en | +0.0635 [-0.0201, +0.1524] | **+0.0825 [+0.0424, +0.1219]** | -0.0190 [-0.1027, +0.0641] | 120 |
| UTMOSv2 (predicted MOS) | bho | +0.0265 [-0.0223, +0.0763] | **+0.1336 [+0.1098, +0.1595]** | *-0.1071 [-0.1517, -0.0621]* | 360 |
| UTMOSv2 (predicted MOS) | all | **+0.0438 [+0.0079, +0.0810]** | **+0.1144 [+0.0967, +0.1319]** | *-0.0705 [-0.1040, -0.0384]* | 720 |
| Part 4 naturalness e31_raw (headline) | hi | *-0.0320 [-0.0527, -0.0108]* | *-0.0474 [-0.0612, -0.0343]* | +0.0154 [-0.0038, +0.0363] | 120 |
| Part 4 naturalness e31_raw (headline) | ta | *-0.0847 [-0.1203, -0.0501]* | *-0.1281 [-0.1532, -0.1042]* | **+0.0433 [+0.0100, +0.0761]** | 120 |
| Part 4 naturalness E52 | hi | *-0.2297 [-0.2779, -0.1823]* | *-0.1454 [-0.1850, -0.1110]* | *-0.0843 [-0.1259, -0.0445]* | 120 |
| Part 4 naturalness E52 | ta | *-0.1137 [-0.1495, -0.0801]* | *-0.1348 [-0.1586, -0.1104]* | +0.0211 [-0.0133, +0.0560] | 120 |
| Part 4 baseline naturalness UTMOS22 | hi | **+0.1941 [+0.1230, +0.2677]** | **+0.0583 [+0.0322, +0.0873]** | **+0.1358 [+0.0711, +0.1983]** | 120 |
| Part 4 baseline naturalness UTMOS22 | ta | **+0.2219 [+0.1602, +0.2899]** | **+0.0888 [+0.0652, +0.1134]** | **+0.1331 [+0.0735, +0.1948]** | 120 |
| Part 4 speaker similarity CAM++ | hi | *-0.6828 [-0.8458, -0.5212]* | *-0.0989 [-0.1774, -0.0228]* | *-0.5839 [-0.7517, -0.4230]* | 120 |
| Part 4 speaker similarity CAM++ | ta | *-0.6901 [-0.8746, -0.5147]* | *-0.1953 [-0.2948, -0.1014]* | *-0.4948 [-0.6636, -0.3369]* | 120 |
| Part 4 baseline speaker similarity WavLM-SV | hi | *-0.0087 [-0.0139, -0.0034]* | *-0.0028 [-0.0049, -0.0007]* | *-0.0059 [-0.0111, -0.0008]* | 120 |
| Part 4 baseline speaker similarity WavLM-SV | ta | *-0.0097 [-0.0136, -0.0056]* | *-0.0048 [-0.0069, -0.0029]* | *-0.0049 [-0.0086, -0.0013]* | 120 |
| Part 4 pronunciation | hi | +0.0156 [-0.0099, +0.0421] | -0.0074 [-0.0174, +0.0016] | +0.0230 [-0.0031, +0.0521] | 120 |
| Part 4 pronunciation | ta | **+0.0512 [+0.0027, +0.1013]** | -0.0015 [-0.0136, +0.0116] | **+0.0527 [+0.0023, +0.1019]** | 120 |
| Part 4 baseline pronunciation GOP | hi | +0.0088 [-0.0042, +0.0224] | -0.0006 [-0.0019, +0.0005] | +0.0095 [-0.0035, +0.0238] | 120 |
| Part 4 baseline pronunciation GOP | ta | **+0.0041 [+0.0020, +0.0065]** | -0.0010 [-0.0027, +0.0001] | **+0.0051 [+0.0025, +0.0080]** | 120 |

## Speaker similarity by enrollment quality (final - zero-shot, v4b)

Enrollment SNR = speech power / power removed by the pipeline's DeepFilterNet step. Median 14.8 dB splits the 12 enrollees into 6 clean and 6 noisy (split fixed before looking at gaps). Paired gaps, simple bootstrap 95 % CI over items. Only 6 enrollees per stratum: item CIs understate the speaker-to-speaker spread.

| enrollee | SNR (dB) | stratum | gap WavLM-SV | gap ECAPA | gap ECAPA vs denoised |
|---|---|---|---|---|---|
| hi_m_TTE_108026 | 31.4 | clean | -0.0013 | -0.0185 | -0.0142 |
| en_m_4976884470 | 28.9 | clean | -0.0114 | -0.0751 | -0.0738 |
| en_f_4976901105 | 24.6 | clean | -0.0009 | -0.0317 | -0.0344 |
| ta_m_5600330365 | 21.0 | clean | +0.0082 | -0.0597 | -0.0403 |
| ta_m_5030592953 | 18.4 | clean | -0.0050 | +0.0095 | +0.0221 |
| en_m_4976900343 | 15.4 | clean | -0.0181 | -0.0638 | +0.0237 |
| hi_m_HSA_111805 | 14.3 | noisy | -0.0266 | -0.0405 | -0.0043 |
| hi_f__Soni92100 | 10.8 | noisy | +0.0043 | -0.0684 | -0.0694 |
| hi_f_RANA_94119 | 9.2 | noisy | -0.0124 | -0.0968 | -0.0149 |
| ta_f_7500368723 | 4.4 | noisy | -0.0070 | -0.0480 | +0.0581 |
| ta_f_7600313215 | 2.6 | noisy | -0.0195 | -0.0600 | -0.0133 |
| en_f_4976888866 | 2.1 | noisy | -0.0097 | -0.1016 | -0.0614 |

| measure | all enrollees | clean (SNR > median) | noisy (SNR <= median) |
|---|---|---|---|
| WavLM-SV vs original (PS) | -0.0083 [-0.0099, -0.0066] (n=720) | -0.0048 [-0.0068, -0.0025] (n=360) | -0.0118 [-0.0145, -0.0093] (n=360) |
| ECAPA vs original | -0.0546 [-0.0593, -0.0495] (n=720) | -0.0399 [-0.0467, -0.0332] (n=360) | -0.0692 [-0.0759, -0.0623] (n=360) |
| WavLM-SV vs denoised enrollment | -0.0041 [-0.0055, -0.0024] (n=720) | -0.0024 [-0.0045, -0.0002] (n=360) | -0.0058 [-0.0081, -0.0034] (n=360) |
| ECAPA vs denoised enrollment | -0.0185 [-0.0233, -0.0136] (n=720) | -0.0195 [-0.0262, -0.0128] (n=360) | -0.0175 [-0.0247, -0.0100] (n=360) |
| CAM++ (Part 4, hi / ta items) | -0.6865 [-0.8076, -0.5691] (n=240) | -0.4502 [-0.5715, -0.3275] (n=120) | -0.9227 [-1.1231, -0.7370] (n=120) |
| WavLM-SV (Part 4 baseline, hi / ta items) | -0.0092 [-0.0126, -0.0058] (n=240) | -0.0076 [-0.0125, -0.0026] (n=120) | -0.0108 [-0.0158, -0.0064] (n=120) |
| Whisper CER (PS; lower = better) | -0.0185 [-0.0249, -0.0122] (n=720) | -0.0203 [-0.0297, -0.0106] (n=360) | -0.0166 [-0.0260, -0.0073] (n=360) |

Spearman over the 12 enrollees, enrollment SNR vs gap: WavLM-SV vs original (PS) +0.40, ECAPA vs original +0.50, ECAPA vs denoised enrollment -0.18

