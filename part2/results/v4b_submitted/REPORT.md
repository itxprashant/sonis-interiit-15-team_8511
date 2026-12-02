# Part 2 evaluation, v4b (720 items): submitted final system and voice-gain baseline

Automatic measures only (no listening test). WavLM-SV = microsoft/wavlm-base-plus-sv cosine to the original enrollment; Whisper CER = openai/whisper-large-v3, language forced (Bhojpuri: Hindi, against the all-Devanagari text), PS normalisation; main-ASR CER = indic-transcribe-flex (hi, ta) / -core (bho) / Whisper (en); UTMOSv2 is a predicted MOS. 95 % CIs: PS Appendix A bootstrap over items (seed 0, 1,000 replicates, positions 24 / 974).

## Systems

- `final_submitted`: the final system, generated with the submitted batch inference command (`src.inference.cli --batch`, all stages incl. automatic enrollment transcript, loudness stage and smooth join)
- `voice_gain_baseline_submitted`: the Part 1 voice-gain baseline: the final chosen Part 2 system trained with the Part 1 baseline manifest (the PS 7-step recipe, about 23 h of Bhojpuri) instead of the full Part 1 pipeline manifest, as the problem statement prescribes
- `zero_shot_submitted`: the declared PS Part 2 baseline (base OmniVoice cloning the enrollment), generated with the frozen baseline command (`src.inference.baseline_cli`: automatic transcript of the original enrollment as the prompt text)
- `final_previous`: the final system before the prompt-text fix (Whisper words as the text of a cut prompt part), earlier per-item scores of the same items

Comparisons: `ps_baseline` = final_submitted vs zero_shot_submitted; `voice_gain` = final_submitted vs voice_gain_baseline_submitted; `vs_previous_prompt_text` = final_submitted vs final_previous. Voice gain = final_submitted vs voice_gain_baseline_submitted on the Bhojpuri items. Every system is scored on the same 720 items with the same tools and settings (`src.evaluation.score`); n per cell is in the tables.

## Means with 95 % CI

| system | language | WavLM-SV (PS) | Whisper CER (PS) | main-ASR CER | Whisper CER vs romanized | ECAPA cosine | WavLM-SV vs denoised enrollment (extra) | ECAPA vs denoised enrollment (extra) | UTMOSv2 (predicted MOS) | duration (s) | n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| final_submitted | hi | 0.951 [0.945, 0.956] | 0.093 [0.079, 0.108] | 0.032 [0.026, 0.038] |  | 0.701 [0.686, 0.715] | 0.955 [0.951, 0.959] | 0.713 [0.697, 0.730] | 2.650 [2.562, 2.735] | 5.460 [4.973, 5.916] | 120 |
| final_submitted | ta | 0.946 [0.941, 0.951] | 0.147 [0.120, 0.176] | 0.058 [0.050, 0.065] |  | 0.685 [0.670, 0.699] | 0.953 [0.948, 0.957] | 0.707 [0.693, 0.720] | 2.618 [2.529, 2.708] | 5.518 [4.950, 6.132] | 120 |
| final_submitted | en | 0.948 [0.942, 0.953] | 0.004 [0.002, 0.008] | 0.004 [0.002, 0.008] |  | 0.698 [0.683, 0.713] | 0.955 [0.951, 0.960] | 0.718 [0.703, 0.733] | 2.770 [2.678, 2.858] | 5.422 [4.944, 5.979] | 120 |
| final_submitted | bho | 0.953 [0.950, 0.955] | 0.199 [0.188, 0.211] | 0.135 [0.125, 0.146] | 0.203 [0.191, 0.214] | 0.705 [0.697, 0.713] | 0.956 [0.953, 0.958] | 0.719 [0.710, 0.728] | 2.632 [2.584, 2.678] | 5.385 [5.176, 5.591] | 360 |
| final_submitted | hi+ta+en | 0.948 [0.945, 0.951] | 0.082 [0.071, 0.092] | 0.031 [0.028, 0.035] |  | 0.695 [0.686, 0.703] | 0.954 [0.952, 0.957] | 0.713 [0.704, 0.722] | 2.679 [2.628, 2.728] | 5.467 [5.166, 5.763] | 360 |
| voice_gain_baseline_submitted | hi | 0.951 [0.946, 0.955] | 0.093 [0.079, 0.109] | 0.035 [0.029, 0.042] |  | 0.689 [0.670, 0.707] | 0.955 [0.950, 0.959] | 0.701 [0.681, 0.722] | 2.670 [2.588, 2.752] | 5.428 [4.937, 5.887] | 120 |
| voice_gain_baseline_submitted | ta | 0.948 [0.943, 0.953] | 0.143 [0.119, 0.169] | 0.056 [0.048, 0.064] |  | 0.681 [0.663, 0.697] | 0.953 [0.948, 0.957] | 0.706 [0.690, 0.721] | 2.583 [2.500, 2.671] | 5.537 [4.964, 6.161] | 120 |
| voice_gain_baseline_submitted | en | 0.951 [0.945, 0.956] | 0.002 [0.001, 0.005] | 0.002 [0.001, 0.005] |  | 0.710 [0.696, 0.724] | 0.958 [0.954, 0.962] | 0.728 [0.713, 0.743] | 2.751 [2.667, 2.837] | 5.427 [4.934, 5.995] | 120 |
| voice_gain_baseline_submitted | bho | 0.952 [0.949, 0.954] | 0.198 [0.186, 0.211] | 0.138 [0.127, 0.148] | 0.201 [0.189, 0.214] | 0.717 [0.709, 0.724] | 0.955 [0.953, 0.957] | 0.730 [0.722, 0.738] | 2.613 [2.563, 2.663] | 5.173 [4.986, 5.355] | 360 |
| voice_gain_baseline_submitted | hi+ta+en | 0.950 [0.947, 0.953] | 0.080 [0.070, 0.089] | 0.031 [0.028, 0.035] |  | 0.693 [0.684, 0.703] | 0.955 [0.953, 0.958] | 0.712 [0.702, 0.722] | 2.668 [2.620, 2.715] | 5.464 [5.156, 5.763] | 360 |
| zero_shot_submitted | hi | 0.959 [0.954, 0.963] | 0.117 [0.100, 0.133] | 0.044 [0.037, 0.052] |  | 0.753 [0.740, 0.765] | 0.959 [0.955, 0.963] | 0.732 [0.715, 0.749] | 2.580 [2.485, 2.671] | 5.088 [4.633, 5.481] | 120 |
| zero_shot_submitted | ta | 0.957 [0.953, 0.961] | 0.152 [0.130, 0.174] | 0.059 [0.048, 0.070] |  | 0.751 [0.738, 0.762] | 0.958 [0.954, 0.962] | 0.731 [0.716, 0.747] | 2.568 [2.497, 2.644] | 6.118 [5.466, 6.876] | 120 |
| zero_shot_submitted | en | 0.961 [0.957, 0.964] | 0.011 [0.005, 0.016] | 0.011 [0.006, 0.016] |  | 0.763 [0.750, 0.775] | 0.963 [0.959, 0.967] | 0.746 [0.729, 0.763] | 2.706 [2.632, 2.782] | 5.316 [4.880, 5.835] | 120 |
| zero_shot_submitted | bho | 0.959 [0.957, 0.961] | 0.224 [0.213, 0.237] | 0.159 [0.148, 0.171] | 0.228 [0.216, 0.241] | 0.753 [0.746, 0.760] | 0.958 [0.956, 0.960] | 0.732 [0.722, 0.742] | 2.605 [2.559, 2.648] | 5.052 [4.861, 5.256] | 360 |
| zero_shot_submitted | hi+ta+en | 0.959 [0.956, 0.961] | 0.093 [0.084, 0.103] | 0.038 [0.033, 0.043] |  | 0.756 [0.748, 0.763] | 0.960 [0.958, 0.962] | 0.736 [0.726, 0.746] | 2.618 [2.571, 2.662] | 5.508 [5.203, 5.821] | 360 |
| final_previous | hi | 0.952 [0.947, 0.956] | 0.107 [0.089, 0.125] | 0.034 [0.028, 0.042] |  | 0.708 [0.694, 0.723] |  |  | 2.654 [2.572, 2.728] | 5.530 [5.088, 5.962] | 120 |
| final_previous | ta | 0.946 [0.940, 0.952] | 0.200 [0.162, 0.242] | 0.108 [0.081, 0.142] |  | 0.663 [0.646, 0.679] |  |  | 2.606 [2.519, 2.690] | 5.456 [4.869, 6.080] | 120 |
| final_previous | en | 0.952 [0.948, 0.957] | 0.012 [0.006, 0.021] | 0.012 [0.006, 0.021] |  | 0.707 [0.693, 0.722] |  |  | 2.761 [2.686, 2.839] | 5.893 [5.398, 6.469] | 120 |
| final_previous | bho | 0.954 [0.952, 0.957] | 0.202 [0.190, 0.215] | 0.138 [0.127, 0.149] | 0.204 [0.192, 0.218] | 0.710 [0.702, 0.717] |  |  | 2.616 [2.570, 2.658] | 5.631 [5.431, 5.830] | 360 |
| final_previous | hi+ta+en | 0.950 [0.947, 0.953] | 0.106 [0.091, 0.121] | 0.052 [0.041, 0.063] |  | 0.693 [0.684, 0.702] |  |  | 2.673 [2.625, 2.716] | 5.626 [5.309, 5.932] | 360 |

## Paired differences (system - baseline, same items)

| comparison | tgt | measure | system | baseline | diff [95 % CI] | n | verdict |
|---|---|---|---|---|---|---|---|
| final_submitted vs zero_shot_submitted | bho | WavLM-SV (PS) | 0.953 | 0.959 | -0.0060 [-0.0079, -0.0040] | 360 | worse |
| final_submitted vs zero_shot_submitted | bho | Whisper CER (PS) | 0.199 | 0.224 | -0.0256 [-0.0344, -0.0165] | 360 | better |
| final_submitted vs zero_shot_submitted | bho | main-ASR CER | 0.135 | 0.159 | -0.0243 [-0.0290, -0.0196] | 360 | better |
| final_submitted vs zero_shot_submitted | bho | Whisper CER vs romanized | 0.203 | 0.228 | -0.0250 [-0.0340, -0.0161] | 360 | better |
| final_submitted vs zero_shot_submitted | bho | ECAPA cosine | 0.705 | 0.753 | -0.0481 [-0.0546, -0.0417] | 360 | worse |
| final_submitted vs zero_shot_submitted | bho | WavLM-SV vs denoised enrollment (extra) | 0.956 | 0.958 | -0.0025 [-0.0045, -0.0006] | 360 | worse |
| final_submitted vs zero_shot_submitted | bho | ECAPA vs denoised enrollment (extra) | 0.719 | 0.732 | -0.0134 [-0.0205, -0.0065] | 360 | worse |
| final_submitted vs zero_shot_submitted | bho | UTMOSv2 (predicted MOS) | 2.632 | 2.605 | +0.0265 [-0.0218, +0.0750] | 360 | n.s. |
| final_submitted vs zero_shot_submitted | bho | duration (s) | 5.385 | 5.052 | +0.3327 [+0.2335, +0.4364] | 360 |  |
| final_submitted vs zero_shot_submitted | en | WavLM-SV (PS) | 0.948 | 0.961 | -0.0130 [-0.0177, -0.0085] | 120 | worse |
| final_submitted vs zero_shot_submitted | en | Whisper CER (PS) | 0.004 | 0.011 | -0.0061 [-0.0127, -0.0000] | 120 | better |
| final_submitted vs zero_shot_submitted | en | main-ASR CER | 0.004 | 0.011 | -0.0061 [-0.0125, -0.0002] | 120 | better |
| final_submitted vs zero_shot_submitted | en | ECAPA cosine | 0.698 | 0.763 | -0.0647 [-0.0760, -0.0550] | 120 | worse |
| final_submitted vs zero_shot_submitted | en | WavLM-SV vs denoised enrollment (extra) | 0.955 | 0.963 | -0.0074 [-0.0112, -0.0039] | 120 | worse |
| final_submitted vs zero_shot_submitted | en | ECAPA vs denoised enrollment (extra) | 0.718 | 0.746 | -0.0276 [-0.0381, -0.0173] | 120 | worse |
| final_submitted vs zero_shot_submitted | en | UTMOSv2 (predicted MOS) | 2.770 | 2.706 | +0.0635 [-0.0196, +0.1514] | 120 | n.s. |
| final_submitted vs zero_shot_submitted | en | duration (s) | 5.422 | 5.316 | +0.1054 [-0.0497, +0.2507] | 120 |  |
| final_submitted vs zero_shot_submitted | hi | WavLM-SV (PS) | 0.951 | 0.959 | -0.0078 [-0.0130, -0.0033] | 120 | worse |
| final_submitted vs zero_shot_submitted | hi | Whisper CER (PS) | 0.093 | 0.117 | -0.0235 [-0.0410, -0.0073] | 120 | better |
| final_submitted vs zero_shot_submitted | hi | main-ASR CER | 0.032 | 0.044 | -0.0123 [-0.0193, -0.0061] | 120 | better |
| final_submitted vs zero_shot_submitted | hi | ECAPA cosine | 0.701 | 0.753 | -0.0525 [-0.0642, -0.0410] | 120 | worse |
| final_submitted vs zero_shot_submitted | hi | WavLM-SV vs denoised enrollment (extra) | 0.955 | 0.959 | -0.0041 [-0.0089, +0.0003] | 120 | n.s. |
| final_submitted vs zero_shot_submitted | hi | ECAPA vs denoised enrollment (extra) | 0.713 | 0.732 | -0.0187 [-0.0312, -0.0052] | 120 | worse |
| final_submitted vs zero_shot_submitted | hi | UTMOSv2 (predicted MOS) | 2.650 | 2.580 | +0.0702 [-0.0174, +0.1672] | 120 | n.s. |
| final_submitted vs zero_shot_submitted | hi | duration (s) | 5.460 | 5.088 | +0.3717 [+0.2027, +0.5382] | 120 |  |
| final_submitted vs zero_shot_submitted | ta | WavLM-SV (PS) | 0.946 | 0.957 | -0.0109 [-0.0145, -0.0067] | 120 | worse |
| final_submitted vs zero_shot_submitted | ta | Whisper CER (PS) | 0.147 | 0.152 | -0.0046 [-0.0274, +0.0189] | 120 | n.s. |
| final_submitted vs zero_shot_submitted | ta | main-ASR CER | 0.058 | 0.059 | -0.0009 [-0.0101, +0.0072] | 120 | n.s. |
| final_submitted vs zero_shot_submitted | ta | ECAPA cosine | 0.685 | 0.751 | -0.0657 [-0.0783, -0.0527] | 120 | worse |
| final_submitted vs zero_shot_submitted | ta | WavLM-SV vs denoised enrollment (extra) | 0.953 | 0.958 | -0.0054 [-0.0093, -0.0015] | 120 | worse |
| final_submitted vs zero_shot_submitted | ta | ECAPA vs denoised enrollment (extra) | 0.707 | 0.731 | -0.0246 [-0.0364, -0.0133] | 120 | worse |
| final_submitted vs zero_shot_submitted | ta | UTMOSv2 (predicted MOS) | 2.618 | 2.568 | +0.0499 [-0.0357, +0.1368] | 120 | n.s. |
| final_submitted vs zero_shot_submitted | ta | duration (s) | 5.518 | 6.118 | -0.6001 [-0.8103, -0.4081] | 120 |  |
| final_submitted vs voice_gain_baseline_submitted | bho | WavLM-SV (PS) | 0.953 | 0.952 | +0.0010 [-0.0013, +0.0032] | 360 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | bho | Whisper CER (PS) | 0.199 | 0.198 | +0.0010 [-0.0083, +0.0092] | 360 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | bho | main-ASR CER | 0.135 | 0.138 | -0.0029 [-0.0059, +0.0000] | 360 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | bho | Whisper CER vs romanized | 0.203 | 0.201 | +0.0017 [-0.0073, +0.0105] | 360 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | bho | ECAPA cosine | 0.705 | 0.717 | -0.0117 [-0.0174, -0.0063] | 360 | worse |
| final_submitted vs voice_gain_baseline_submitted | bho | WavLM-SV vs denoised enrollment (extra) | 0.956 | 0.955 | +0.0007 [-0.0016, +0.0029] | 360 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | bho | ECAPA vs denoised enrollment (extra) | 0.719 | 0.730 | -0.0113 [-0.0172, -0.0052] | 360 | worse |
| final_submitted vs voice_gain_baseline_submitted | bho | UTMOSv2 (predicted MOS) | 2.632 | 2.613 | +0.0191 [-0.0159, +0.0554] | 360 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | bho | duration (s) | 5.385 | 5.173 | +0.2119 [+0.1452, +0.2867] | 360 |  |
| final_submitted vs voice_gain_baseline_submitted | en | WavLM-SV (PS) | 0.948 | 0.951 | -0.0030 [-0.0064, +0.0003] | 120 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | en | Whisper CER (PS) | 0.004 | 0.002 | +0.0020 [+0.0002, +0.0042] | 120 | worse |
| final_submitted vs voice_gain_baseline_submitted | en | main-ASR CER | 0.004 | 0.002 | +0.0020 [+0.0002, +0.0046] | 120 | worse |
| final_submitted vs voice_gain_baseline_submitted | en | ECAPA cosine | 0.698 | 0.710 | -0.0117 [-0.0196, -0.0033] | 120 | worse |
| final_submitted vs voice_gain_baseline_submitted | en | WavLM-SV vs denoised enrollment (extra) | 0.955 | 0.958 | -0.0028 [-0.0056, +0.0000] | 120 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | en | ECAPA vs denoised enrollment (extra) | 0.718 | 0.728 | -0.0096 [-0.0168, -0.0021] | 120 | worse |
| final_submitted vs voice_gain_baseline_submitted | en | UTMOSv2 (predicted MOS) | 2.770 | 2.751 | +0.0182 [-0.0455, +0.0850] | 120 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | en | duration (s) | 5.422 | 5.427 | -0.0054 [-0.0632, +0.0544] | 120 |  |
| final_submitted vs voice_gain_baseline_submitted | hi | WavLM-SV (PS) | 0.951 | 0.951 | -0.0003 [-0.0036, +0.0029] | 120 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | hi | Whisper CER (PS) | 0.093 | 0.093 | -0.0002 [-0.0150, +0.0150] | 120 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | hi | main-ASR CER | 0.032 | 0.035 | -0.0033 [-0.0078, +0.0009] | 120 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | hi | ECAPA cosine | 0.701 | 0.689 | +0.0117 [+0.0004, +0.0218] | 120 | better |
| final_submitted vs voice_gain_baseline_submitted | hi | WavLM-SV vs denoised enrollment (extra) | 0.955 | 0.955 | +0.0004 [-0.0032, +0.0041] | 120 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | hi | ECAPA vs denoised enrollment (extra) | 0.713 | 0.701 | +0.0117 [+0.0012, +0.0229] | 120 | better |
| final_submitted vs voice_gain_baseline_submitted | hi | UTMOSv2 (predicted MOS) | 2.650 | 2.670 | -0.0197 [-0.0890, +0.0461] | 120 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | hi | duration (s) | 5.460 | 5.428 | +0.0322 [-0.0066, +0.0721] | 120 |  |
| final_submitted vs voice_gain_baseline_submitted | ta | WavLM-SV (PS) | 0.946 | 0.948 | -0.0018 [-0.0053, +0.0016] | 120 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | ta | Whisper CER (PS) | 0.147 | 0.143 | +0.0046 [-0.0099, +0.0204] | 120 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | ta | main-ASR CER | 0.058 | 0.056 | +0.0014 [-0.0021, +0.0052] | 120 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | ta | ECAPA cosine | 0.685 | 0.681 | +0.0046 [-0.0076, +0.0160] | 120 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | ta | WavLM-SV vs denoised enrollment (extra) | 0.953 | 0.953 | -0.0005 [-0.0037, +0.0027] | 120 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | ta | ECAPA vs denoised enrollment (extra) | 0.707 | 0.706 | +0.0009 [-0.0102, +0.0118] | 120 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | ta | UTMOSv2 (predicted MOS) | 2.618 | 2.583 | +0.0352 [-0.0403, +0.1072] | 120 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | ta | duration (s) | 5.518 | 5.537 | -0.0193 [-0.0714, +0.0323] | 120 |  |
| final_submitted vs final_previous | bho | WavLM-SV (PS) | 0.953 | 0.954 | -0.0016 [-0.0034, +0.0001] | 360 | n.s. |
| final_submitted vs final_previous | bho | Whisper CER (PS) | 0.199 | 0.202 | -0.0032 [-0.0104, +0.0048] | 360 | n.s. |
| final_submitted vs final_previous | bho | main-ASR CER | 0.135 | 0.138 | -0.0032 [-0.0063, -0.0001] | 360 | better |
| final_submitted vs final_previous | bho | Whisper CER vs romanized | 0.203 | 0.204 | -0.0016 [-0.0094, +0.0062] | 360 | n.s. |
| final_submitted vs final_previous | bho | ECAPA cosine | 0.705 | 0.710 | -0.0047 [-0.0102, +0.0004] | 360 | n.s. |
| final_submitted vs final_previous | bho | UTMOSv2 (predicted MOS) | 2.632 | 2.616 | +0.0164 [-0.0167, +0.0528] | 360 | n.s. |
| final_submitted vs final_previous | bho | duration (s) | 5.385 | 5.631 | -0.2468 [-0.2937, -0.2005] | 360 |  |
| final_submitted vs final_previous | en | WavLM-SV (PS) | 0.948 | 0.952 | -0.0045 [-0.0095, +0.0001] | 120 | n.s. |
| final_submitted vs final_previous | en | Whisper CER (PS) | 0.004 | 0.012 | -0.0078 [-0.0169, -0.0001] | 120 | better |
| final_submitted vs final_previous | en | main-ASR CER | 0.004 | 0.012 | -0.0078 [-0.0166, -0.0008] | 120 | better |
| final_submitted vs final_previous | en | ECAPA cosine | 0.698 | 0.707 | -0.0093 [-0.0173, -0.0006] | 120 | worse |
| final_submitted vs final_previous | en | UTMOSv2 (predicted MOS) | 2.770 | 2.761 | +0.0087 [-0.0641, +0.0743] | 120 | n.s. |
| final_submitted vs final_previous | en | duration (s) | 5.422 | 5.893 | -0.4715 [-0.6632, -0.2978] | 120 |  |
| final_submitted vs final_previous | hi | WavLM-SV (PS) | 0.951 | 0.952 | -0.0009 [-0.0051, +0.0030] | 120 | n.s. |
| final_submitted vs final_previous | hi | Whisper CER (PS) | 0.093 | 0.107 | -0.0135 [-0.0297, +0.0034] | 120 | n.s. |
| final_submitted vs final_previous | hi | main-ASR CER | 0.032 | 0.034 | -0.0025 [-0.0069, +0.0017] | 120 | n.s. |
| final_submitted vs final_previous | hi | ECAPA cosine | 0.701 | 0.708 | -0.0074 [-0.0187, +0.0034] | 120 | n.s. |
| final_submitted vs final_previous | hi | UTMOSv2 (predicted MOS) | 2.650 | 2.654 | -0.0040 [-0.0843, +0.0743] | 120 | n.s. |
| final_submitted vs final_previous | hi | duration (s) | 5.460 | 5.530 | -0.0698 [-0.2150, +0.0517] | 120 |  |
| final_submitted vs final_previous | ta | WavLM-SV (PS) | 0.946 | 0.946 | -0.0002 [-0.0049, +0.0047] | 120 | n.s. |
| final_submitted vs final_previous | ta | Whisper CER (PS) | 0.147 | 0.200 | -0.0528 [-0.0897, -0.0193] | 120 | better |
| final_submitted vs final_previous | ta | main-ASR CER | 0.058 | 0.108 | -0.0504 [-0.0830, -0.0233] | 120 | better |
| final_submitted vs final_previous | ta | ECAPA cosine | 0.685 | 0.663 | +0.0227 [+0.0087, +0.0374] | 120 | better |
| final_submitted vs final_previous | ta | UTMOSv2 (predicted MOS) | 2.618 | 2.606 | +0.0123 [-0.0604, +0.0939] | 120 | n.s. |
| final_submitted vs final_previous | ta | duration (s) | 5.518 | 5.456 | +0.0620 [-0.1505, +0.2767] | 120 |  |

## Paired differences per (enrollment, target) pair

| comparison | pair | measure | system | baseline | diff [95 % CI] | n | verdict |
|---|---|---|---|---|---|---|---|
| final_submitted vs zero_shot_submitted | en>bho | WavLM-SV (PS) | 0.952 | 0.962 | -0.0096 [-0.0129, -0.0064] | 120 | worse |
| final_submitted vs zero_shot_submitted | en>bho | Whisper CER (PS) | 0.187 | 0.186 | +0.0010 [-0.0128, +0.0143] | 120 | n.s. |
| final_submitted vs zero_shot_submitted | en>bho | main-ASR CER | 0.134 | 0.145 | -0.0107 [-0.0173, -0.0042] | 120 | better |
| final_submitted vs zero_shot_submitted | en>bho | Whisper CER vs romanized | 0.191 | 0.189 | +0.0013 [-0.0131, +0.0144] | 120 | n.s. |
| final_submitted vs zero_shot_submitted | en>bho | ECAPA cosine | 0.667 | 0.727 | -0.0603 [-0.0721, -0.0481] | 120 | worse |
| final_submitted vs zero_shot_submitted | en>bho | WavLM-SV vs denoised enrollment (extra) | 0.949 | 0.959 | -0.0095 [-0.0129, -0.0059] | 120 | worse |
| final_submitted vs zero_shot_submitted | en>bho | ECAPA vs denoised enrollment (extra) | 0.658 | 0.688 | -0.0295 [-0.0426, -0.0171] | 120 | worse |
| final_submitted vs zero_shot_submitted | en>bho | UTMOSv2 (predicted MOS) | 2.637 | 2.727 | -0.0906 [-0.1667, -0.0169] | 120 | worse |
| final_submitted vs zero_shot_submitted | en>bho | duration (s) | 5.317 | 5.856 | -0.5387 [-0.6329, -0.4418] | 120 |  |
| final_submitted vs zero_shot_submitted | en>en | WavLM-SV (PS) | 0.964 | 0.971 | -0.0068 [-0.0115, -0.0027] | 40 | worse |
| final_submitted vs zero_shot_submitted | en>en | Whisper CER (PS) | 0.007 | 0.004 | +0.0028 [-0.0053, +0.0122] | 40 | n.s. |
| final_submitted vs zero_shot_submitted | en>en | main-ASR CER | 0.007 | 0.004 | +0.0028 [-0.0047, +0.0122] | 40 | n.s. |
| final_submitted vs zero_shot_submitted | en>en | ECAPA cosine | 0.696 | 0.760 | -0.0631 [-0.0810, -0.0463] | 40 | worse |
| final_submitted vs zero_shot_submitted | en>en | WavLM-SV vs denoised enrollment (extra) | 0.968 | 0.971 | -0.0026 [-0.0064, +0.0008] | 40 | n.s. |
| final_submitted vs zero_shot_submitted | en>en | ECAPA vs denoised enrollment (extra) | 0.693 | 0.730 | -0.0375 [-0.0518, -0.0230] | 40 | worse |
| final_submitted vs zero_shot_submitted | en>en | UTMOSv2 (predicted MOS) | 2.779 | 2.772 | +0.0063 [-0.1123, +0.1332] | 40 | n.s. |
| final_submitted vs zero_shot_submitted | en>en | duration (s) | 5.447 | 5.995 | -0.5473 [-0.7538, -0.3310] | 40 |  |
| final_submitted vs zero_shot_submitted | en>hi | WavLM-SV (PS) | 0.950 | 0.964 | -0.0142 [-0.0205, -0.0082] | 40 | worse |
| final_submitted vs zero_shot_submitted | en>hi | Whisper CER (PS) | 0.072 | 0.098 | -0.0268 [-0.0553, -0.0011] | 40 | better |
| final_submitted vs zero_shot_submitted | en>hi | main-ASR CER | 0.031 | 0.041 | -0.0100 [-0.0233, -0.0004] | 40 | better |
| final_submitted vs zero_shot_submitted | en>hi | ECAPA cosine | 0.662 | 0.729 | -0.0674 [-0.0885, -0.0491] | 40 | worse |
| final_submitted vs zero_shot_submitted | en>hi | WavLM-SV vs denoised enrollment (extra) | 0.950 | 0.961 | -0.0109 [-0.0174, -0.0048] | 40 | worse |
| final_submitted vs zero_shot_submitted | en>hi | ECAPA vs denoised enrollment (extra) | 0.649 | 0.694 | -0.0446 [-0.0661, -0.0229] | 40 | worse |
| final_submitted vs zero_shot_submitted | en>hi | UTMOSv2 (predicted MOS) | 2.622 | 2.679 | -0.0569 [-0.1975, +0.0792] | 40 | n.s. |
| final_submitted vs zero_shot_submitted | en>hi | duration (s) | 5.362 | 5.859 | -0.4968 [-0.6890, -0.3008] | 40 |  |
| final_submitted vs zero_shot_submitted | en>ta | WavLM-SV (PS) | 0.951 | 0.962 | -0.0105 [-0.0175, -0.0045] | 40 | worse |
| final_submitted vs zero_shot_submitted | en>ta | Whisper CER (PS) | 0.146 | 0.150 | -0.0050 [-0.0514, +0.0398] | 40 | n.s. |
| final_submitted vs zero_shot_submitted | en>ta | main-ASR CER | 0.057 | 0.047 | +0.0100 [-0.0044, +0.0234] | 40 | n.s. |
| final_submitted vs zero_shot_submitted | en>ta | ECAPA cosine | 0.639 | 0.736 | -0.0967 [-0.1167, -0.0776] | 40 | worse |
| final_submitted vs zero_shot_submitted | en>ta | WavLM-SV vs denoised enrollment (extra) | 0.952 | 0.960 | -0.0080 [-0.0153, -0.0010] | 40 | worse |
| final_submitted vs zero_shot_submitted | en>ta | ECAPA vs denoised enrollment (extra) | 0.648 | 0.697 | -0.0483 [-0.0669, -0.0291] | 40 | worse |
| final_submitted vs zero_shot_submitted | en>ta | UTMOSv2 (predicted MOS) | 2.562 | 2.611 | -0.0491 [-0.1791, +0.0848] | 40 | n.s. |
| final_submitted vs zero_shot_submitted | en>ta | duration (s) | 5.488 | 7.130 | -1.6420 [-1.9823, -1.3220] | 40 |  |
| final_submitted vs zero_shot_submitted | hi>bho | WavLM-SV (PS) | 0.957 | 0.962 | -0.0049 [-0.0082, -0.0017] | 120 | worse |
| final_submitted vs zero_shot_submitted | hi>bho | Whisper CER (PS) | 0.198 | 0.225 | -0.0264 [-0.0403, -0.0135] | 120 | better |
| final_submitted vs zero_shot_submitted | hi>bho | main-ASR CER | 0.136 | 0.160 | -0.0232 [-0.0323, -0.0145] | 120 | better |
| final_submitted vs zero_shot_submitted | hi>bho | Whisper CER vs romanized | 0.202 | 0.228 | -0.0259 [-0.0380, -0.0128] | 120 | better |
| final_submitted vs zero_shot_submitted | hi>bho | ECAPA cosine | 0.734 | 0.784 | -0.0496 [-0.0601, -0.0390] | 120 | worse |
| final_submitted vs zero_shot_submitted | hi>bho | WavLM-SV vs denoised enrollment (extra) | 0.965 | 0.964 | +0.0010 [-0.0019, +0.0038] | 120 | n.s. |
| final_submitted vs zero_shot_submitted | hi>bho | ECAPA vs denoised enrollment (extra) | 0.758 | 0.779 | -0.0213 [-0.0329, -0.0097] | 120 | worse |
| final_submitted vs zero_shot_submitted | hi>bho | UTMOSv2 (predicted MOS) | 2.695 | 2.727 | -0.0325 [-0.0958, +0.0282] | 120 | n.s. |
| final_submitted vs zero_shot_submitted | hi>bho | duration (s) | 6.072 | 4.998 | +1.0741 [+0.8908, +1.2453] | 120 |  |
| final_submitted vs zero_shot_submitted | hi>en | WavLM-SV (PS) | 0.941 | 0.960 | -0.0193 [-0.0281, -0.0109] | 40 | worse |
| final_submitted vs zero_shot_submitted | hi>en | Whisper CER (PS) | 0.003 | 0.019 | -0.0158 [-0.0300, -0.0042] | 40 | better |
| final_submitted vs zero_shot_submitted | hi>en | main-ASR CER | 0.003 | 0.019 | -0.0158 [-0.0295, -0.0042] | 40 | better |
| final_submitted vs zero_shot_submitted | hi>en | ECAPA cosine | 0.688 | 0.773 | -0.0849 [-0.1047, -0.0671] | 40 | worse |
| final_submitted vs zero_shot_submitted | hi>en | WavLM-SV vs denoised enrollment (extra) | 0.952 | 0.962 | -0.0103 [-0.0171, -0.0043] | 40 | worse |
| final_submitted vs zero_shot_submitted | hi>en | ECAPA vs denoised enrollment (extra) | 0.718 | 0.767 | -0.0485 [-0.0666, -0.0297] | 40 | worse |
| final_submitted vs zero_shot_submitted | hi>en | UTMOSv2 (predicted MOS) | 2.822 | 2.788 | +0.0345 [-0.0933, +0.1604] | 40 | n.s. |
| final_submitted vs zero_shot_submitted | hi>en | duration (s) | 6.091 | 5.351 | +0.7397 [+0.4762, +1.0467] | 40 |  |
| final_submitted vs zero_shot_submitted | hi>hi | WavLM-SV (PS) | 0.955 | 0.963 | -0.0075 [-0.0192, +0.0013] | 40 | n.s. |
| final_submitted vs zero_shot_submitted | hi>hi | Whisper CER (PS) | 0.094 | 0.123 | -0.0286 [-0.0602, +0.0046] | 40 | n.s. |
| final_submitted vs zero_shot_submitted | hi>hi | main-ASR CER | 0.032 | 0.048 | -0.0161 [-0.0302, -0.0055] | 40 | better |
| final_submitted vs zero_shot_submitted | hi>hi | ECAPA cosine | 0.724 | 0.775 | -0.0505 [-0.0706, -0.0310] | 40 | worse |
| final_submitted vs zero_shot_submitted | hi>hi | WavLM-SV vs denoised enrollment (extra) | 0.961 | 0.965 | -0.0034 [-0.0136, +0.0051] | 40 | n.s. |
| final_submitted vs zero_shot_submitted | hi>hi | ECAPA vs denoised enrollment (extra) | 0.748 | 0.767 | -0.0197 [-0.0377, -0.0025] | 40 | worse |
| final_submitted vs zero_shot_submitted | hi>hi | UTMOSv2 (predicted MOS) | 2.741 | 2.694 | +0.0475 [-0.0731, +0.1597] | 40 | n.s. |
| final_submitted vs zero_shot_submitted | hi>hi | duration (s) | 6.018 | 5.053 | +0.9657 [+0.7815, +1.1633] | 40 |  |
| final_submitted vs zero_shot_submitted | hi>ta | WavLM-SV (PS) | 0.950 | 0.962 | -0.0125 [-0.0199, -0.0054] | 40 | worse |
| final_submitted vs zero_shot_submitted | hi>ta | Whisper CER (PS) | 0.143 | 0.147 | -0.0048 [-0.0385, +0.0248] | 40 | n.s. |
| final_submitted vs zero_shot_submitted | hi>ta | main-ASR CER | 0.056 | 0.061 | -0.0042 [-0.0165, +0.0079] | 40 | n.s. |
| final_submitted vs zero_shot_submitted | hi>ta | ECAPA cosine | 0.693 | 0.746 | -0.0522 [-0.0750, -0.0285] | 40 | worse |
| final_submitted vs zero_shot_submitted | hi>ta | WavLM-SV vs denoised enrollment (extra) | 0.958 | 0.965 | -0.0069 [-0.0133, -0.0006] | 40 | worse |
| final_submitted vs zero_shot_submitted | hi>ta | ECAPA vs denoised enrollment (extra) | 0.721 | 0.744 | -0.0222 [-0.0404, -0.0043] | 40 | worse |
| final_submitted vs zero_shot_submitted | hi>ta | UTMOSv2 (predicted MOS) | 2.844 | 2.675 | +0.1689 [+0.0474, +0.2896] | 40 | better |
| final_submitted vs zero_shot_submitted | hi>ta | duration (s) | 5.738 | 6.010 | -0.2723 [-0.4855, -0.0528] | 40 |  |
| final_submitted vs zero_shot_submitted | ta>bho | WavLM-SV (PS) | 0.949 | 0.953 | -0.0035 [-0.0073, +0.0003] | 120 | n.s. |
| final_submitted vs zero_shot_submitted | ta>bho | Whisper CER (PS) | 0.212 | 0.263 | -0.0512 [-0.0681, -0.0357] | 120 | better |
| final_submitted vs zero_shot_submitted | ta>bho | main-ASR CER | 0.134 | 0.173 | -0.0391 [-0.0474, -0.0305] | 120 | better |
| final_submitted vs zero_shot_submitted | ta>bho | Whisper CER vs romanized | 0.215 | 0.266 | -0.0504 [-0.0669, -0.0345] | 120 | better |
| final_submitted vs zero_shot_submitted | ta>bho | ECAPA cosine | 0.713 | 0.748 | -0.0345 [-0.0474, -0.0227] | 120 | worse |
| final_submitted vs zero_shot_submitted | ta>bho | WavLM-SV vs denoised enrollment (extra) | 0.953 | 0.952 | +0.0010 [-0.0026, +0.0049] | 120 | n.s. |
| final_submitted vs zero_shot_submitted | ta>bho | ECAPA vs denoised enrollment (extra) | 0.739 | 0.729 | +0.0106 [-0.0006, +0.0224] | 120 | n.s. |
| final_submitted vs zero_shot_submitted | ta>bho | UTMOSv2 (predicted MOS) | 2.564 | 2.362 | +0.2025 [+0.0915, +0.3090] | 120 | better |
| final_submitted vs zero_shot_submitted | ta>bho | duration (s) | 4.765 | 4.302 | +0.4627 [+0.4264, +0.4991] | 120 |  |
| final_submitted vs zero_shot_submitted | ta>en | WavLM-SV (PS) | 0.938 | 0.951 | -0.0130 [-0.0235, -0.0027] | 40 | worse |
| final_submitted vs zero_shot_submitted | ta>en | Whisper CER (PS) | 0.003 | 0.009 | -0.0052 [-0.0168, +0.0031] | 40 | n.s. |
| final_submitted vs zero_shot_submitted | ta>en | main-ASR CER | 0.003 | 0.009 | -0.0052 [-0.0154, +0.0037] | 40 | n.s. |
| final_submitted vs zero_shot_submitted | ta>en | ECAPA cosine | 0.710 | 0.756 | -0.0461 [-0.0606, -0.0316] | 40 | worse |
| final_submitted vs zero_shot_submitted | ta>en | WavLM-SV vs denoised enrollment (extra) | 0.946 | 0.956 | -0.0092 [-0.0176, -0.0007] | 40 | worse |
| final_submitted vs zero_shot_submitted | ta>en | ECAPA vs denoised enrollment (extra) | 0.744 | 0.741 | +0.0033 [-0.0145, +0.0214] | 40 | n.s. |
| final_submitted vs zero_shot_submitted | ta>en | UTMOSv2 (predicted MOS) | 2.708 | 2.559 | +0.1495 [-0.0405, +0.3396] | 40 | n.s. |
| final_submitted vs zero_shot_submitted | ta>en | duration (s) | 4.727 | 4.603 | +0.1237 [+0.0407, +0.2170] | 40 |  |
| final_submitted vs zero_shot_submitted | ta>hi | WavLM-SV (PS) | 0.948 | 0.950 | -0.0017 [-0.0101, +0.0076] | 40 | n.s. |
| final_submitted vs zero_shot_submitted | ta>hi | Whisper CER (PS) | 0.114 | 0.129 | -0.0152 [-0.0420, +0.0143] | 40 | n.s. |
| final_submitted vs zero_shot_submitted | ta>hi | main-ASR CER | 0.033 | 0.044 | -0.0107 [-0.0189, -0.0035] | 40 | better |
| final_submitted vs zero_shot_submitted | ta>hi | ECAPA cosine | 0.716 | 0.755 | -0.0394 [-0.0584, -0.0205] | 40 | worse |
| final_submitted vs zero_shot_submitted | ta>hi | WavLM-SV vs denoised enrollment (extra) | 0.953 | 0.952 | +0.0018 [-0.0059, +0.0111] | 40 | n.s. |
| final_submitted vs zero_shot_submitted | ta>hi | ECAPA vs denoised enrollment (extra) | 0.742 | 0.734 | +0.0082 [-0.0169, +0.0332] | 40 | n.s. |
| final_submitted vs zero_shot_submitted | ta>hi | UTMOSv2 (predicted MOS) | 2.587 | 2.367 | +0.2201 [+0.0392, +0.4319] | 40 | better |
| final_submitted vs zero_shot_submitted | ta>hi | duration (s) | 4.999 | 4.353 | +0.6460 [+0.4045, +0.9070] | 40 |  |
| final_submitted vs zero_shot_submitted | ta>ta | WavLM-SV (PS) | 0.937 | 0.947 | -0.0097 [-0.0170, -0.0018] | 40 | worse |
| final_submitted vs zero_shot_submitted | ta>ta | Whisper CER (PS) | 0.154 | 0.158 | -0.0040 [-0.0410, +0.0368] | 40 | n.s. |
| final_submitted vs zero_shot_submitted | ta>ta | main-ASR CER | 0.060 | 0.068 | -0.0086 [-0.0269, +0.0070] | 40 | n.s. |
| final_submitted vs zero_shot_submitted | ta>ta | ECAPA cosine | 0.723 | 0.772 | -0.0483 [-0.0682, -0.0272] | 40 | worse |
| final_submitted vs zero_shot_submitted | ta>ta | WavLM-SV vs denoised enrollment (extra) | 0.948 | 0.949 | -0.0013 [-0.0084, +0.0057] | 40 | n.s. |
| final_submitted vs zero_shot_submitted | ta>ta | ECAPA vs denoised enrollment (extra) | 0.751 | 0.754 | -0.0033 [-0.0261, +0.0189] | 40 | n.s. |
| final_submitted vs zero_shot_submitted | ta>ta | UTMOSv2 (predicted MOS) | 2.448 | 2.418 | +0.0298 [-0.1456, +0.1999] | 40 | n.s. |
| final_submitted vs zero_shot_submitted | ta>ta | duration (s) | 5.328 | 5.214 | +0.1140 [-0.1430, +0.3450] | 40 |  |
| final_submitted vs voice_gain_baseline_submitted | en>bho | WavLM-SV (PS) | 0.952 | 0.955 | -0.0033 [-0.0067, +0.0001] | 120 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | en>bho | Whisper CER (PS) | 0.187 | 0.188 | -0.0008 [-0.0132, +0.0119] | 120 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | en>bho | main-ASR CER | 0.134 | 0.135 | -0.0014 [-0.0057, +0.0031] | 120 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | en>bho | Whisper CER vs romanized | 0.191 | 0.190 | +0.0013 [-0.0116, +0.0143] | 120 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | en>bho | ECAPA cosine | 0.667 | 0.682 | -0.0152 [-0.0247, -0.0054] | 120 | worse |
| final_submitted vs voice_gain_baseline_submitted | en>bho | WavLM-SV vs denoised enrollment (extra) | 0.949 | 0.955 | -0.0054 [-0.0088, -0.0020] | 120 | worse |
| final_submitted vs voice_gain_baseline_submitted | en>bho | ECAPA vs denoised enrollment (extra) | 0.658 | 0.665 | -0.0066 [-0.0166, +0.0020] | 120 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | en>bho | UTMOSv2 (predicted MOS) | 2.637 | 2.559 | +0.0774 [+0.0243, +0.1327] | 120 | better |
| final_submitted vs voice_gain_baseline_submitted | en>bho | duration (s) | 5.317 | 5.421 | -0.1036 [-0.1275, -0.0795] | 120 |  |
| final_submitted vs voice_gain_baseline_submitted | en>en | WavLM-SV (PS) | 0.964 | 0.967 | -0.0032 [-0.0069, -0.0002] | 40 | worse |
| final_submitted vs voice_gain_baseline_submitted | en>en | Whisper CER (PS) | 0.007 | 0.005 | +0.0022 [+0.0000, +0.0065] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | en>en | main-ASR CER | 0.007 | 0.005 | +0.0022 [+0.0000, +0.0087] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | en>en | ECAPA cosine | 0.696 | 0.720 | -0.0232 [-0.0405, -0.0082] | 40 | worse |
| final_submitted vs voice_gain_baseline_submitted | en>en | WavLM-SV vs denoised enrollment (extra) | 0.968 | 0.970 | -0.0021 [-0.0056, +0.0013] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | en>en | ECAPA vs denoised enrollment (extra) | 0.693 | 0.716 | -0.0232 [-0.0377, -0.0097] | 40 | worse |
| final_submitted vs voice_gain_baseline_submitted | en>en | UTMOSv2 (predicted MOS) | 2.779 | 2.721 | +0.0574 [-0.0580, +0.1720] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | en>en | duration (s) | 5.447 | 5.520 | -0.0727 [-0.1250, -0.0327] | 40 |  |
| final_submitted vs voice_gain_baseline_submitted | en>hi | WavLM-SV (PS) | 0.950 | 0.951 | -0.0012 [-0.0088, +0.0072] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | en>hi | Whisper CER (PS) | 0.072 | 0.083 | -0.0118 [-0.0362, +0.0091] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | en>hi | main-ASR CER | 0.031 | 0.031 | -0.0004 [-0.0036, +0.0023] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | en>hi | ECAPA cosine | 0.662 | 0.641 | +0.0209 [+0.0004, +0.0419] | 40 | better |
| final_submitted vs voice_gain_baseline_submitted | en>hi | WavLM-SV vs denoised enrollment (extra) | 0.950 | 0.950 | +0.0005 [-0.0079, +0.0096] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | en>hi | ECAPA vs denoised enrollment (extra) | 0.649 | 0.630 | +0.0198 [-0.0003, +0.0434] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | en>hi | UTMOSv2 (predicted MOS) | 2.622 | 2.581 | +0.0409 [-0.0822, +0.1651] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | en>hi | duration (s) | 5.362 | 5.349 | +0.0132 [-0.0298, +0.0675] | 40 |  |
| final_submitted vs voice_gain_baseline_submitted | en>ta | WavLM-SV (PS) | 0.951 | 0.952 | -0.0004 [-0.0065, +0.0053] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | en>ta | Whisper CER (PS) | 0.146 | 0.130 | +0.0155 [-0.0136, +0.0473] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | en>ta | main-ASR CER | 0.057 | 0.052 | +0.0055 [-0.0001, +0.0115] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | en>ta | ECAPA cosine | 0.639 | 0.620 | +0.0188 [-0.0014, +0.0381] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | en>ta | WavLM-SV vs denoised enrollment (extra) | 0.952 | 0.951 | +0.0006 [-0.0047, +0.0060] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | en>ta | ECAPA vs denoised enrollment (extra) | 0.648 | 0.642 | +0.0058 [-0.0136, +0.0262] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | en>ta | UTMOSv2 (predicted MOS) | 2.562 | 2.504 | +0.0574 [-0.0660, +0.1860] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | en>ta | duration (s) | 5.488 | 5.575 | -0.0873 [-0.1928, +0.0097] | 40 |  |
| final_submitted vs voice_gain_baseline_submitted | hi>bho | WavLM-SV (PS) | 0.957 | 0.952 | +0.0052 [+0.0008, +0.0091] | 120 | better |
| final_submitted vs voice_gain_baseline_submitted | hi>bho | Whisper CER (PS) | 0.198 | 0.197 | +0.0013 [-0.0113, +0.0136] | 120 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | hi>bho | main-ASR CER | 0.136 | 0.140 | -0.0031 [-0.0085, +0.0024] | 120 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | hi>bho | Whisper CER vs romanized | 0.202 | 0.201 | +0.0012 [-0.0103, +0.0135] | 120 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | hi>bho | ECAPA cosine | 0.734 | 0.738 | -0.0032 [-0.0146, +0.0077] | 120 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | hi>bho | WavLM-SV vs denoised enrollment (extra) | 0.965 | 0.957 | +0.0083 [+0.0048, +0.0118] | 120 | better |
| final_submitted vs voice_gain_baseline_submitted | hi>bho | ECAPA vs denoised enrollment (extra) | 0.758 | 0.762 | -0.0039 [-0.0148, +0.0073] | 120 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | hi>bho | UTMOSv2 (predicted MOS) | 2.695 | 2.782 | -0.0877 [-0.1455, -0.0312] | 120 | worse |
| final_submitted vs voice_gain_baseline_submitted | hi>bho | duration (s) | 6.072 | 5.282 | +0.7900 [+0.6101, +0.9682] | 120 |  |
| final_submitted vs voice_gain_baseline_submitted | hi>en | WavLM-SV (PS) | 0.941 | 0.950 | -0.0089 [-0.0147, -0.0029] | 40 | worse |
| final_submitted vs voice_gain_baseline_submitted | hi>en | Whisper CER (PS) | 0.003 | 0.001 | +0.0017 [+0.0000, +0.0045] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | hi>en | main-ASR CER | 0.003 | 0.001 | +0.0017 [+0.0000, +0.0045] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | hi>en | ECAPA cosine | 0.688 | 0.697 | -0.0085 [-0.0211, +0.0044] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | hi>en | WavLM-SV vs denoised enrollment (extra) | 0.952 | 0.960 | -0.0079 [-0.0136, -0.0021] | 40 | worse |
| final_submitted vs voice_gain_baseline_submitted | hi>en | ECAPA vs denoised enrollment (extra) | 0.718 | 0.724 | -0.0051 [-0.0189, +0.0079] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | hi>en | UTMOSv2 (predicted MOS) | 2.822 | 2.874 | -0.0523 [-0.1729, +0.0635] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | hi>en | duration (s) | 6.091 | 5.991 | +0.1000 [-0.0845, +0.2615] | 40 |  |
| final_submitted vs voice_gain_baseline_submitted | hi>hi | WavLM-SV (PS) | 0.955 | 0.953 | +0.0017 [-0.0026, +0.0054] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | hi>hi | Whisper CER (PS) | 0.094 | 0.088 | +0.0057 [-0.0129, +0.0293] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | hi>hi | main-ASR CER | 0.032 | 0.040 | -0.0083 [-0.0196, +0.0004] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | hi>hi | ECAPA cosine | 0.724 | 0.732 | -0.0084 [-0.0210, +0.0052] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | hi>hi | WavLM-SV vs denoised enrollment (extra) | 0.961 | 0.960 | +0.0014 [-0.0031, +0.0052] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | hi>hi | ECAPA vs denoised enrollment (extra) | 0.748 | 0.754 | -0.0064 [-0.0188, +0.0058] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | hi>hi | UTMOSv2 (predicted MOS) | 2.741 | 2.772 | -0.0307 [-0.1441, +0.0706] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | hi>hi | duration (s) | 6.018 | 5.933 | +0.0858 [+0.0148, +0.1730] | 40 |  |
| final_submitted vs voice_gain_baseline_submitted | hi>ta | WavLM-SV (PS) | 0.950 | 0.951 | -0.0008 [-0.0061, +0.0048] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | hi>ta | Whisper CER (PS) | 0.143 | 0.150 | -0.0070 [-0.0280, +0.0122] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | hi>ta | main-ASR CER | 0.056 | 0.059 | -0.0030 [-0.0104, +0.0040] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | hi>ta | ECAPA cosine | 0.693 | 0.684 | +0.0090 [-0.0087, +0.0278] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | hi>ta | WavLM-SV vs denoised enrollment (extra) | 0.958 | 0.957 | +0.0011 [-0.0036, +0.0058] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | hi>ta | ECAPA vs denoised enrollment (extra) | 0.721 | 0.707 | +0.0142 [-0.0033, +0.0321] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | hi>ta | UTMOSv2 (predicted MOS) | 2.844 | 2.808 | +0.0361 [-0.0747, +0.1473] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | hi>ta | duration (s) | 5.738 | 5.755 | -0.0173 [-0.0595, +0.0202] | 40 |  |
| final_submitted vs voice_gain_baseline_submitted | ta>bho | WavLM-SV (PS) | 0.949 | 0.949 | +0.0010 [-0.0028, +0.0047] | 120 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | ta>bho | Whisper CER (PS) | 0.212 | 0.209 | +0.0025 [-0.0203, +0.0218] | 120 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | ta>bho | main-ASR CER | 0.134 | 0.139 | -0.0042 [-0.0092, +0.0011] | 120 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | ta>bho | Whisper CER vs romanized | 0.215 | 0.213 | +0.0027 [-0.0204, +0.0218] | 120 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | ta>bho | ECAPA cosine | 0.713 | 0.730 | -0.0168 [-0.0269, -0.0076] | 120 | worse |
| final_submitted vs voice_gain_baseline_submitted | ta>bho | WavLM-SV vs denoised enrollment (extra) | 0.953 | 0.954 | -0.0009 [-0.0044, +0.0027] | 120 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | ta>bho | ECAPA vs denoised enrollment (extra) | 0.739 | 0.763 | -0.0234 [-0.0343, -0.0129] | 120 | worse |
| final_submitted vs voice_gain_baseline_submitted | ta>bho | UTMOSv2 (predicted MOS) | 2.564 | 2.497 | +0.0675 [-0.0031, +0.1364] | 120 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | ta>bho | duration (s) | 4.765 | 4.815 | -0.0506 [-0.1160, +0.0102] | 120 |  |
| final_submitted vs voice_gain_baseline_submitted | ta>en | WavLM-SV (PS) | 0.938 | 0.935 | +0.0030 [-0.0034, +0.0092] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | ta>en | Whisper CER (PS) | 0.003 | 0.001 | +0.0022 [+0.0000, +0.0065] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | ta>en | main-ASR CER | 0.003 | 0.001 | +0.0022 [+0.0000, +0.0065] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | ta>en | ECAPA cosine | 0.710 | 0.713 | -0.0033 [-0.0145, +0.0083] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | ta>en | WavLM-SV vs denoised enrollment (extra) | 0.946 | 0.945 | +0.0017 [-0.0038, +0.0070] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | ta>en | ECAPA vs denoised enrollment (extra) | 0.744 | 0.744 | -0.0003 [-0.0110, +0.0113] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | ta>en | UTMOSv2 (predicted MOS) | 2.708 | 2.659 | +0.0496 [-0.0464, +0.1575] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | ta>en | duration (s) | 4.727 | 4.770 | -0.0435 [-0.0785, -0.0150] | 40 |  |
| final_submitted vs voice_gain_baseline_submitted | ta>hi | WavLM-SV (PS) | 0.948 | 0.949 | -0.0014 [-0.0071, +0.0036] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | ta>hi | Whisper CER (PS) | 0.114 | 0.109 | +0.0054 [-0.0318, +0.0429] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | ta>hi | main-ASR CER | 0.033 | 0.035 | -0.0011 [-0.0075, +0.0077] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | ta>hi | ECAPA cosine | 0.716 | 0.693 | +0.0226 [+0.0006, +0.0439] | 40 | better |
| final_submitted vs voice_gain_baseline_submitted | ta>hi | WavLM-SV vs denoised enrollment (extra) | 0.953 | 0.954 | -0.0006 [-0.0052, +0.0037] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | ta>hi | ECAPA vs denoised enrollment (extra) | 0.742 | 0.721 | +0.0218 [-0.0013, +0.0439] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | ta>hi | UTMOSv2 (predicted MOS) | 2.587 | 2.656 | -0.0693 [-0.1769, +0.0411] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | ta>hi | duration (s) | 4.999 | 5.001 | -0.0025 [-0.0782, +0.0585] | 40 |  |
| final_submitted vs voice_gain_baseline_submitted | ta>ta | WavLM-SV (PS) | 0.937 | 0.941 | -0.0041 [-0.0105, +0.0018] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | ta>ta | Whisper CER (PS) | 0.154 | 0.149 | +0.0052 [-0.0197, +0.0332] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | ta>ta | main-ASR CER | 0.060 | 0.058 | +0.0017 [-0.0038, +0.0077] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | ta>ta | ECAPA cosine | 0.723 | 0.737 | -0.0140 [-0.0356, +0.0065] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | ta>ta | WavLM-SV vs denoised enrollment (extra) | 0.948 | 0.951 | -0.0032 [-0.0087, +0.0024] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | ta>ta | ECAPA vs denoised enrollment (extra) | 0.751 | 0.768 | -0.0173 [-0.0366, +0.0031] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | ta>ta | UTMOSv2 (predicted MOS) | 2.448 | 2.436 | +0.0120 [-0.1395, +0.1625] | 40 | n.s. |
| final_submitted vs voice_gain_baseline_submitted | ta>ta | duration (s) | 5.328 | 5.281 | +0.0465 [-0.0170, +0.1417] | 40 |  |
| final_submitted vs final_previous | en>bho | WavLM-SV (PS) | 0.952 | 0.953 | -0.0006 [-0.0038, +0.0026] | 120 | n.s. |
| final_submitted vs final_previous | en>bho | Whisper CER (PS) | 0.187 | 0.183 | +0.0036 [-0.0089, +0.0159] | 120 | n.s. |
| final_submitted vs final_previous | en>bho | main-ASR CER | 0.134 | 0.132 | +0.0017 [-0.0027, +0.0064] | 120 | n.s. |
| final_submitted vs final_previous | en>bho | Whisper CER vs romanized | 0.191 | 0.187 | +0.0039 [-0.0090, +0.0165] | 120 | n.s. |
| final_submitted vs final_previous | en>bho | ECAPA cosine | 0.667 | 0.679 | -0.0119 [-0.0217, -0.0027] | 120 | worse |
| final_submitted vs final_previous | en>bho | UTMOSv2 (predicted MOS) | 2.637 | 2.577 | +0.0594 [+0.0062, +0.1156] | 120 | better |
| final_submitted vs final_previous | en>bho | duration (s) | 5.317 | 5.484 | -0.1669 [-0.2335, -0.1039] | 120 |  |
| final_submitted vs final_previous | en>en | WavLM-SV (PS) | 0.964 | 0.966 | -0.0022 [-0.0069, +0.0029] | 40 | n.s. |
| final_submitted vs final_previous | en>en | Whisper CER (PS) | 0.007 | 0.003 | +0.0042 [-0.0022, +0.0132] | 40 | n.s. |
| final_submitted vs final_previous | en>en | main-ASR CER | 0.007 | 0.003 | +0.0042 [-0.0023, +0.0133] | 40 | n.s. |
| final_submitted vs final_previous | en>en | ECAPA cosine | 0.696 | 0.703 | -0.0062 [-0.0223, +0.0092] | 40 | n.s. |
| final_submitted vs final_previous | en>en | UTMOSv2 (predicted MOS) | 2.779 | 2.712 | +0.0661 [-0.0436, +0.1720] | 40 | n.s. |
| final_submitted vs final_previous | en>en | duration (s) | 5.447 | 5.276 | +0.1713 [+0.0615, +0.2920] | 40 |  |
| final_submitted vs final_previous | en>hi | WavLM-SV (PS) | 0.950 | 0.950 | -0.0001 [-0.0063, +0.0059] | 40 | n.s. |
| final_submitted vs final_previous | en>hi | Whisper CER (PS) | 0.072 | 0.087 | -0.0156 [-0.0383, -0.0005] | 40 | better |
| final_submitted vs final_previous | en>hi | main-ASR CER | 0.031 | 0.036 | -0.0050 [-0.0116, +0.0007] | 40 | n.s. |
| final_submitted vs final_previous | en>hi | ECAPA cosine | 0.662 | 0.659 | +0.0029 [-0.0134, +0.0183] | 40 | n.s. |
| final_submitted vs final_previous | en>hi | UTMOSv2 (predicted MOS) | 2.622 | 2.531 | +0.0910 [-0.0213, +0.2007] | 40 | n.s. |
| final_submitted vs final_previous | en>hi | duration (s) | 5.362 | 5.354 | +0.0082 [-0.0965, +0.1192] | 40 |  |
| final_submitted vs final_previous | en>ta | WavLM-SV (PS) | 0.951 | 0.953 | -0.0020 [-0.0070, +0.0031] | 40 | n.s. |
| final_submitted vs final_previous | en>ta | Whisper CER (PS) | 0.146 | 0.155 | -0.0099 [-0.0296, +0.0054] | 40 | n.s. |
| final_submitted vs final_previous | en>ta | main-ASR CER | 0.057 | 0.055 | +0.0017 [-0.0050, +0.0081] | 40 | n.s. |
| final_submitted vs final_previous | en>ta | ECAPA cosine | 0.639 | 0.626 | +0.0128 [-0.0066, +0.0329] | 40 | n.s. |
| final_submitted vs final_previous | en>ta | UTMOSv2 (predicted MOS) | 2.562 | 2.579 | -0.0177 [-0.1482, +0.1236] | 40 | n.s. |
| final_submitted vs final_previous | en>ta | duration (s) | 5.488 | 5.356 | +0.1320 [-0.0410, +0.3110] | 40 |  |
| final_submitted vs final_previous | hi>bho | WavLM-SV (PS) | 0.957 | 0.959 | -0.0023 [-0.0052, +0.0005] | 120 | n.s. |
| final_submitted vs final_previous | hi>bho | Whisper CER (PS) | 0.198 | 0.206 | -0.0082 [-0.0218, +0.0032] | 120 | n.s. |
| final_submitted vs final_previous | hi>bho | main-ASR CER | 0.136 | 0.143 | -0.0071 [-0.0134, -0.0008] | 120 | better |
| final_submitted vs final_previous | hi>bho | Whisper CER vs romanized | 0.202 | 0.210 | -0.0082 [-0.0212, +0.0046] | 120 | n.s. |
| final_submitted vs final_previous | hi>bho | ECAPA cosine | 0.734 | 0.738 | -0.0038 [-0.0121, +0.0043] | 120 | n.s. |
| final_submitted vs final_previous | hi>bho | UTMOSv2 (predicted MOS) | 2.695 | 2.689 | +0.0061 [-0.0508, +0.0625] | 120 | n.s. |
| final_submitted vs final_previous | hi>bho | duration (s) | 6.072 | 6.443 | -0.3702 [-0.4244, -0.3173] | 120 |  |
| final_submitted vs final_previous | hi>en | WavLM-SV (PS) | 0.941 | 0.957 | -0.0156 [-0.0228, -0.0090] | 40 | worse |
| final_submitted vs final_previous | hi>en | Whisper CER (PS) | 0.003 | 0.021 | -0.0175 [-0.0366, -0.0015] | 40 | better |
| final_submitted vs final_previous | hi>en | main-ASR CER | 0.003 | 0.021 | -0.0175 [-0.0395, -0.0009] | 40 | better |
| final_submitted vs final_previous | hi>en | ECAPA cosine | 0.688 | 0.700 | -0.0119 [-0.0257, +0.0032] | 40 | n.s. |
| final_submitted vs final_previous | hi>en | UTMOSv2 (predicted MOS) | 2.822 | 2.827 | -0.0053 [-0.1374, +0.1249] | 40 | n.s. |
| final_submitted vs final_previous | hi>en | duration (s) | 6.091 | 6.811 | -0.7198 [-1.0440, -0.4535] | 40 |  |
| final_submitted vs final_previous | hi>hi | WavLM-SV (PS) | 0.955 | 0.961 | -0.0054 [-0.0146, +0.0019] | 40 | n.s. |
| final_submitted vs final_previous | hi>hi | Whisper CER (PS) | 0.094 | 0.107 | -0.0134 [-0.0487, +0.0198] | 40 | n.s. |
| final_submitted vs final_previous | hi>hi | main-ASR CER | 0.032 | 0.036 | -0.0042 [-0.0142, +0.0016] | 40 | n.s. |
| final_submitted vs final_previous | hi>hi | ECAPA cosine | 0.724 | 0.743 | -0.0188 [-0.0382, +0.0034] | 40 | n.s. |
| final_submitted vs final_previous | hi>hi | UTMOSv2 (predicted MOS) | 2.741 | 2.768 | -0.0271 [-0.1717, +0.1085] | 40 | n.s. |
| final_submitted vs final_previous | hi>hi | duration (s) | 6.018 | 5.777 | +0.2410 [+0.0760, +0.4095] | 40 |  |
| final_submitted vs final_previous | hi>ta | WavLM-SV (PS) | 0.950 | 0.944 | +0.0060 [-0.0033, +0.0154] | 40 | n.s. |
| final_submitted vs final_previous | hi>ta | Whisper CER (PS) | 0.143 | 0.114 | +0.0285 [-0.0002, +0.0578] | 40 | n.s. |
| final_submitted vs final_previous | hi>ta | main-ASR CER | 0.056 | 0.054 | +0.0023 [-0.0057, +0.0098] | 40 | n.s. |
| final_submitted vs final_previous | hi>ta | ECAPA cosine | 0.693 | 0.663 | +0.0301 [+0.0068, +0.0578] | 40 | better |
| final_submitted vs final_previous | hi>ta | UTMOSv2 (predicted MOS) | 2.844 | 2.773 | +0.0706 [-0.0298, +0.1663] | 40 | n.s. |
| final_submitted vs final_previous | hi>ta | duration (s) | 5.738 | 5.768 | -0.0300 [-0.1428, +0.0767] | 40 |  |
| final_submitted vs final_previous | ta>bho | WavLM-SV (PS) | 0.949 | 0.951 | -0.0019 [-0.0047, +0.0009] | 120 | n.s. |
| final_submitted vs final_previous | ta>bho | Whisper CER (PS) | 0.212 | 0.216 | -0.0049 [-0.0185, +0.0093] | 120 | n.s. |
| final_submitted vs final_previous | ta>bho | main-ASR CER | 0.134 | 0.138 | -0.0041 [-0.0091, +0.0007] | 120 | n.s. |
| final_submitted vs final_previous | ta>bho | Whisper CER vs romanized | 0.215 | 0.216 | -0.0005 [-0.0156, +0.0152] | 120 | n.s. |
| final_submitted vs final_previous | ta>bho | ECAPA cosine | 0.713 | 0.712 | +0.0016 [-0.0072, +0.0113] | 120 | n.s. |
| final_submitted vs final_previous | ta>bho | UTMOSv2 (predicted MOS) | 2.564 | 2.581 | -0.0164 [-0.0812, +0.0519] | 120 | n.s. |
| final_submitted vs final_previous | ta>bho | duration (s) | 4.765 | 4.968 | -0.2032 [-0.3228, -0.0848] | 120 |  |
| final_submitted vs final_previous | ta>en | WavLM-SV (PS) | 0.938 | 0.934 | +0.0042 [-0.0057, +0.0144] | 40 | n.s. |
| final_submitted vs final_previous | ta>en | Whisper CER (PS) | 0.003 | 0.014 | -0.0102 [-0.0248, +0.0018] | 40 | n.s. |
| final_submitted vs final_previous | ta>en | main-ASR CER | 0.003 | 0.014 | -0.0102 [-0.0265, +0.0018] | 40 | n.s. |
| final_submitted vs final_previous | ta>en | ECAPA cosine | 0.710 | 0.719 | -0.0097 [-0.0265, +0.0046] | 40 | n.s. |
| final_submitted vs final_previous | ta>en | UTMOSv2 (predicted MOS) | 2.708 | 2.743 | -0.0348 [-0.1584, +0.0751] | 40 | n.s. |
| final_submitted vs final_previous | ta>en | duration (s) | 4.727 | 5.593 | -0.8660 [-1.2560, -0.4978] | 40 |  |
| final_submitted vs final_previous | ta>hi | WavLM-SV (PS) | 0.948 | 0.945 | +0.0028 [-0.0041, +0.0096] | 40 | n.s. |
| final_submitted vs final_previous | ta>hi | Whisper CER (PS) | 0.114 | 0.126 | -0.0115 [-0.0406, +0.0146] | 40 | n.s. |
| final_submitted vs final_previous | ta>hi | main-ASR CER | 0.033 | 0.032 | +0.0017 [-0.0049, +0.0102] | 40 | n.s. |
| final_submitted vs final_previous | ta>hi | ECAPA cosine | 0.716 | 0.722 | -0.0064 [-0.0257, +0.0150] | 40 | n.s. |
| final_submitted vs final_previous | ta>hi | UTMOSv2 (predicted MOS) | 2.587 | 2.663 | -0.0759 [-0.2294, +0.0731] | 40 | n.s. |
| final_submitted vs final_previous | ta>hi | duration (s) | 4.999 | 5.458 | -0.4587 [-0.7560, -0.1650] | 40 |  |
| final_submitted vs final_previous | ta>ta | WavLM-SV (PS) | 0.937 | 0.942 | -0.0047 [-0.0134, +0.0038] | 40 | n.s. |
| final_submitted vs final_previous | ta>ta | Whisper CER (PS) | 0.154 | 0.331 | -0.1770 [-0.2631, -0.1000] | 40 | better |
| final_submitted vs final_previous | ta>ta | main-ASR CER | 0.060 | 0.215 | -0.1551 [-0.2454, -0.0789] | 40 | better |
| final_submitted vs final_previous | ta>ta | ECAPA cosine | 0.723 | 0.698 | +0.0252 [-0.0048, +0.0552] | 40 | n.s. |
| final_submitted vs final_previous | ta>ta | UTMOSv2 (predicted MOS) | 2.448 | 2.464 | -0.0159 [-0.1604, +0.1235] | 40 | n.s. |
| final_submitted vs final_previous | ta>ta | duration (s) | 5.328 | 5.244 | +0.0840 [-0.4495, +0.7277] | 40 |  |

## Voice gain (Bhojpuri items, key part1_voice)

| measure | system | voice-gain baseline | diff [95 % CI] | n | verdict |
|---|---|---|---|---|---|
| WavLM-SV (PS) | 0.953 | 0.952 | +0.0010 [-0.0014, +0.0033] | 360 | n.s. |
| Whisper CER (PS) | 0.199 | 0.198 | +0.0010 [-0.0080, +0.0092] | 360 | n.s. |
| main-ASR CER | 0.135 | 0.138 | -0.0029 [-0.0061, +0.0001] | 360 | n.s. |
| Whisper CER vs romanized | 0.203 | 0.201 | +0.0017 [-0.0074, +0.0100] | 360 | n.s. |
| ECAPA cosine | 0.705 | 0.717 | -0.0117 [-0.0176, -0.0059] | 360 | worse |
| WavLM-SV vs denoised enrollment (extra) | 0.956 | 0.955 | +0.0007 [-0.0016, +0.0028] | 360 | n.s. |
| ECAPA vs denoised enrollment (extra) | 0.719 | 0.730 | -0.0113 [-0.0170, -0.0053] | 360 | worse |
| UTMOSv2 (predicted MOS) | 2.632 | 2.613 | +0.0191 [-0.0201, +0.0580] | 360 | n.s. |
| duration (s) | 5.385 | 5.173 | +0.2119 [+0.1380, +0.2836] | 360 |  |
| share Whisper CER > 0.5 | 0.003 | 0.011 | -0.0083 | 360 |  |

## Tamil CER

Diagnosis of the ta CER of `final_submitted` against `voice_gain_baseline_submitted` and the other systems on the same 120 ta-target items (per-item details; plain means, no CI).

| system | n | Whisper CER mean | median | items > 0.5 | main-ASR CER mean | median | items > 0.5 | duration (s) |
|---|---|---|---|---|---|---|---|---|
| final_submitted | 120 | 0.147 | 0.106 | 10 | 0.058 | 0.043 | 0 | 5.52 |
| voice_gain_baseline_submitted | 120 | 0.143 | 0.101 | 10 | 0.056 | 0.041 | 0 | 5.54 |
| zero_shot_submitted | 120 | 0.152 | 0.116 | 2 | 0.059 | 0.035 | 0 | 6.12 |
| final_previous | 120 | 0.200 | 0.114 | 20 | 0.108 | 0.043 | 7 | 5.46 |

**Gap concentration** (per-item Whisper CER difference `final_submitted` - `voice_gain_baseline_submitted`, mean +0.0046): 20 items worse by > 0.05, 17 better by > 0.05, 83 within 0.05; median difference +0.0000. The worst 1 item carries 79% of the summed gap (mean difference without it +0.0010); the worst 5 items carry 231% of the summed gap (mean difference without them -0.0062); the worst 10 items carry 322% of the summed gap (mean difference without them -0.0110).

| enrollee | final_submitted Whisper CER | voice_gain_baseline_submitted Whisper CER | zero_shot_submitted Whisper CER | final_previous Whisper CER | final_submitted main-ASR CER | voice_gain_baseline_submitted main-ASR CER | duration final_submitted / voice_gain_baseline_submitted |
|---|---|---|---|---|---|---|---|
| en_f_4976888866 | 0.152 | 0.100 | 0.195 | 0.154 | 0.053 | 0.054 | 0.97 |
| en_f_4976901105 | 0.110 | 0.123 | 0.138 | 0.139 | 0.059 | 0.051 | 1.02 |
| en_m_4976884470 | 0.171 | 0.167 | 0.157 | 0.164 | 0.060 | 0.054 | 0.99 |
| en_m_4976900343 | 0.148 | 0.130 | 0.111 | 0.165 | 0.056 | 0.048 | 0.99 |
| hi_f_RANA_94119 | 0.145 | 0.151 | 0.200 | 0.117 | 0.056 | 0.066 | 1.00 |
| hi_f__Soni92100 | 0.108 | 0.132 | 0.090 | 0.103 | 0.049 | 0.049 | 1.00 |
| hi_m_HSA_111805 | 0.153 | 0.144 | 0.157 | 0.103 | 0.057 | 0.061 | 1.00 |
| hi_m_TTE_108026 | 0.164 | 0.171 | 0.143 | 0.134 | 0.064 | 0.062 | 1.01 |
| ta_f_7500368723 | 0.126 | 0.095 | 0.108 | 0.193 | 0.052 | 0.053 | 1.02 |
| ta_f_7600313215 | 0.148 | 0.148 | 0.146 | 0.174 | 0.050 | 0.052 | 1.00 |
| ta_m_5030592953 | 0.171 | 0.168 | 0.221 | 0.224 | 0.061 | 0.066 | 0.99 |
| ta_m_5600330365 | 0.172 | 0.185 | 0.158 | 0.733 | 0.076 | 0.062 | 1.00 |

**Enrollee ta_m_5600330365** (ta enrollment): 10 ta items, mean Whisper CER 0.172 for `final_submitted` vs 0.185 for `voice_gain_baseline_submitted`, 0.158 for `zero_shot_submitted`, 0.733 for `final_previous`; it carries -25% of the summed gap. Without this enrollee: `final_submitted` 0.145 vs `voice_gain_baseline_submitted` 0.139 (Whisper CER), 0.056 vs 0.056 (main-ASR CER). Output duration `final_submitted` / `voice_gain_baseline_submitted` on its items: 1.00 (all other ta items: 1.00).

The same enrollee on the other target languages (`final_submitted` vs `voice_gain_baseline_submitted`):

| target | n | Whisper CER ours | Whisper CER ref | duration ratio ours / ref |
|---|---|---|---|---|
| hi | 10 | 0.171 | 0.104 | 1.00 |
| ta | 10 | 0.172 | 0.185 | 1.00 |
| en | 10 | 0.001 | 0.001 | 0.99 |
| bho | 30 | 0.194 | 0.198 | 0.90 |

The 5 worst ta items of `final_submitted` (Whisper CER):

| item | enrollee | CER final_submitted | CER voice_gain_baseline_submitted | CER zero_shot_submitted | CER final_previous | main-ASR CER final_submitted | duration final_submitted / voice_gain_baseline_submitted / zero_shot_submitted / final_previous (s) |
|---|---|---|---|---|---|---|---|
| hi_m_HSA_111805/hi>ta/06 | hi_m_HSA_111805 | 0.595 | 0.595 | 0.486 | 0.243 | 0.108 | 2.68 / 2.68 / 2.92 / 2.52 |
| ta_m_5030592953/ta>ta/06 | ta_m_5030592953 | 0.595 | 0.541 | 0.324 | 0.541 | 0.108 | 2.00 / 2.08 / 2.08 / 2.36 |
| ta_m_5600330365/ta>ta/06 | ta_m_5600330365 | 0.595 | 0.595 | 0.432 | 0.784 | 0.108 | 2.36 / 2.36 / 2.76 / 1.68 |
| en_m_4976884470/en>ta/06 | en_m_4976884470 | 0.595 | 0.595 | 0.541 | 0.541 | 0.108 | 2.32 / 2.30 / 2.80 / 2.32 |
| en_f_4976888866/en>ta/06 | en_f_4976888866 | 0.595 | 0.162 | 0.405 | 0.568 | 0.108 | 2.80 / 2.79 / 3.64 / 2.80 |

- `hi_m_HSA_111805|hi>ta|06`
  - reference: நான் வந்துவிட்டு ரெட்மி லெவென் பிரைம்
  - `final_submitted` Whisper: நா வந்துட்டு Redmi 11 Prime
  - `final_submitted` main ASR: நான் வந்துட்டு ரெட்மி லெவன் ப்ரைம்
  - `voice_gain_baseline_submitted` Whisper: நா வந்துட்டு Redmi 11 Prime
- `ta_m_5030592953|ta>ta|06`
  - reference: நான் வந்துவிட்டு ரெட்மி லெவென் பிரைம்
  - `final_submitted` Whisper: நா வந்துட்டு Redmi 11 Prime
  - `final_submitted` main ASR: நான் வந்துட்டு ரெட்மி லெவன் ப்ரைம்
  - `voice_gain_baseline_submitted` Whisper: நான் வந்துட்டு, Redmi 11 Prime,
- `ta_m_5600330365|ta>ta|06`
  - reference: நான் வந்துவிட்டு ரெட்மி லெவென் பிரைம்
  - `final_submitted` Whisper: நா வந்துட்டு Redmi 11 Prime
  - `final_submitted` main ASR: நான் வந்துட்டு ரெட்மி லெவன் ப்ரைம்
  - `voice_gain_baseline_submitted` Whisper: நா வந்துட்டு, Redmi 11 Prime
- `en_m_4976884470|en>ta|06`
  - reference: நான் வந்துவிட்டு ரெட்மி லெவென் பிரைம்
  - `final_submitted` Whisper: நா வந்துட்டு Redmi 11 Prime
  - `final_submitted` main ASR: நான் வந்துட்டு ரெட்மி லெவன் ப்ரைம்
  - `voice_gain_baseline_submitted` Whisper: நா வந்துட்டு Redmi 11 Prime
- `en_f_4976888866|en>ta|06`
  - reference: நான் வந்துவிட்டு ரெட்மி லெவென் பிரைம்
  - `final_submitted` Whisper: நா வந்துட்டு Redmi 11 Prime
  - `final_submitted` main ASR: நான் வந்துட்டு ரெட்மி லெவன் ப்ரைம்
  - `voice_gain_baseline_submitted` Whisper: நா வந்துட்டு ரெட் மி லெவன் பிரைம்
