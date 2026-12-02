# Soft-prompt OmniVoice, emotion-matched native prompts — results

Emotion arm: OmniVoice with per-language deep soft prompts only (model frozen), trained 72k steps (`runs/a_emo/checkpoint-72000`, resumed from step 8000 after the folder move) on pvc prompts whose native part is Rasa speech in the emotion of the target sentence. Systems are numbered as on the listening page.

**Metrics** (all objective; **no human listening test has been run**): CER = whisper-large-v3, language forced, PS normalisation (NFC → lowercase → strip punctuation → collapse whitespace); sim = WavLM-base-plus-sv cosine to the enrollment (PS speaker metric); ecapa = spkrec-ecapa-voxceleb cosine to the enrollment; ecapa_nat = ECAPA cosine to the native voice in the prompt (Rasa voice for the emotion prompts; leakage, lower is better); lid_tgt = MMS-LID-4017 posterior of the target language. Means, [95 % bootstrap CI] where n ≥ 20.

**What these numbers cannot show:** whether the emotion is heard. No metric here measures emotion; the showcase exists to be listened to. Emotion labels of v4 sentences are text-only Qwen3-4B-Instruct-2507 guesses (68 % / 54 % accurate on Rasa Hindi / Tamil); the showcase uses the Rasa actors' own labels.

Sources (per clip): `showcase_details/details_*.csv` (showcase); `../eval_omni_v4/{base,a_emo_final}/details*.csv` (v4).

## 1. Emotion showcase (28 Rasa acted sentences: hi/ta × 7 emotions × female/male enrollee)

Per system × target language (n = 14 each):

| system | tgt | n | cer | sim | ecapa | ecapa_nat | lid_tgt |
|---|---|---|---|---|---|---|---|
| 1 zero-shot OmniVoice (no cascade) | hi | 14 | 0.055 | 0.958 | 0.762 | 0.200 | 0.893 |
| 1 zero-shot OmniVoice (no cascade) | ta | 14 | 0.098 | 0.962 | 0.750 | 0.256 | 0.909 |
| 2 zero-shot cascade, emotion prompts | hi | 14 | 0.043 | 0.964 | 0.726 | 0.243 | 0.833 |
| 2 zero-shot cascade, emotion prompts | ta | 14 | 0.130 | 0.958 | 0.725 | 0.283 | 0.984 |
| 3 OmniVoice trained (soft prompts, emotion) | hi | 14 | 0.049 | 0.955 | 0.722 | 0.222 | 0.895 |
| 3 OmniVoice trained (soft prompts, emotion) | ta | 14 | 0.107 | 0.955 | 0.703 | 0.253 | 0.924 |
| 4 Seed-VC trained (B-ws) | hi | 14 | 0.047 | 0.959 | 0.737 | 0.253 | 0.907 |
| 4 Seed-VC trained (B-ws) | ta | 14 | 0.144 | 0.955 | 0.721 | 0.316 | 0.947 |
| 5 Seed-VC trained (B-it) | hi | 14 | 0.071 | 0.957 | 0.724 | 0.234 | 0.890 |
| 5 Seed-VC trained (B-it) | ta | 14 | 0.352 | 0.963 | 0.745 | 0.299 | 0.923 |
| 6 both trained (B-ws) | hi | 14 | 0.057 | 0.956 | 0.700 | 0.211 | 0.892 |
| 6 both trained (B-ws) | ta | 14 | 0.099 | 0.955 | 0.699 | 0.277 | 0.999 |
| 7 both trained (B-it) | hi | 14 | 0.043 | 0.963 | 0.694 | 0.216 | 0.909 |
| 7 both trained (B-it) | ta | 14 | 0.105 | 0.956 | 0.708 | 0.252 | 0.972 |
| 8 EZ-VC converter, base OmniVoice | hi | 14 | 0.056 | 0.960 | 0.723 | 0.260 | 0.863 |
| 8 EZ-VC converter, base OmniVoice | ta | 14 | 0.179 | 0.964 | 0.720 | 0.311 | 0.946 |
| 9 EZ-VC converter + OmniVoice trained | hi | 14 | 0.051 | 0.961 | 0.722 | 0.235 | 0.838 |
| 9 EZ-VC converter + OmniVoice trained | ta | 14 | 0.146 | 0.960 | 0.695 | 0.279 | 0.931 |

Per system, both languages (n = 28):

| system | n | cer | sim | ecapa | ecapa_nat | lid_tgt |
|---|---|---|---|---|---|---|
| 1 zero-shot OmniVoice (no cascade) | 28 | 0.077 [0.052, 0.112] | 0.960 [0.947, 0.970] | 0.756 [0.727, 0.784] | 0.228 | 0.901 |
| 2 zero-shot cascade, emotion prompts | 28 | 0.087 [0.053, 0.134] | 0.961 [0.952, 0.969] | 0.725 [0.698, 0.750] | 0.263 | 0.909 |
| 3 OmniVoice trained (soft prompts, emotion) | 28 | 0.078 [0.052, 0.112] | 0.955 [0.948, 0.962] | 0.712 [0.686, 0.736] | 0.237 | 0.910 |
| 4 Seed-VC trained (B-ws) | 28 | 0.095 [0.053, 0.149] | 0.957 [0.948, 0.965] | 0.729 [0.703, 0.752] | 0.285 | 0.927 |
| 5 Seed-VC trained (B-it) | 28 | 0.211 [0.070, 0.476] | 0.960 [0.951, 0.968] | 0.735 [0.710, 0.759] | 0.266 | 0.906 |
| 6 both trained (B-ws) | 28 | 0.078 [0.048, 0.121] | 0.956 [0.948, 0.963] | 0.699 [0.670, 0.728] | 0.244 | 0.945 |
| 7 both trained (B-it) | 28 | 0.074 [0.048, 0.113] | 0.960 [0.952, 0.968] | 0.701 [0.667, 0.731] | 0.234 | 0.941 |
| 8 EZ-VC converter, base OmniVoice | 28 | 0.117 [0.075, 0.169] | 0.962 [0.956, 0.968] | 0.721 [0.697, 0.746] | 0.286 | 0.905 |
| 9 EZ-VC converter + OmniVoice trained | 28 | 0.099 [0.059, 0.150] | 0.960 [0.952, 0.968] | 0.709 [0.683, 0.737] | 0.257 | 0.884 |

### Paired differences on the showcase items

Negative ΔCER / Δecapa_nat and positive Δsim / Δecapa are improvements.

| comparison | what | tgt | n | Δcer | Δsim | Δecapa | Δecapa_nat |
|---|---|---|---|---|---|---|---|
| 3 OmniVoice trained (soft prompts, emotion) − 2 zero-shot cascade, emotion prompts | training (soft prompts), emotion prompts, base Seed-VC | hi | 14 | 0.005 | -0.009 | -0.004 | -0.021 |
| 3 OmniVoice trained (soft prompts, emotion) − 2 zero-shot cascade, emotion prompts | training (soft prompts), emotion prompts, base Seed-VC | ta | 14 | -0.023 | -0.003 | -0.022 | -0.031 |
| 3 OmniVoice trained (soft prompts, emotion) − 2 zero-shot cascade, emotion prompts | training (soft prompts), emotion prompts, base Seed-VC | all | 28 | -0.009 [-0.028, 0.006] | -0.006 [-0.011, 0.000] | -0.013 [-0.034, 0.010] | -0.026 [-0.051, 0.002] |
| 6 both trained (B-ws) − 4 Seed-VC trained (B-ws) | training, emotion prompts, B-ws | hi | 14 | 0.010 | -0.003 | -0.037 | -0.043 |
| 6 both trained (B-ws) − 4 Seed-VC trained (B-ws) | training, emotion prompts, B-ws | ta | 14 | -0.045 | 0.000 | -0.022 | -0.039 |
| 6 both trained (B-ws) − 4 Seed-VC trained (B-ws) | training, emotion prompts, B-ws | all | 28 | -0.017 [-0.060, 0.014] | -0.001 [-0.006, 0.004] | -0.029 [-0.051, -0.009] | -0.041 [-0.067, -0.014] |
| 7 both trained (B-it) − 5 Seed-VC trained (B-it) | training, emotion prompts, B-it | hi | 14 | -0.028 | 0.007 | -0.030 | -0.018 |
| 7 both trained (B-it) − 5 Seed-VC trained (B-it) | training, emotion prompts, B-it | ta | 14 | -0.247 | -0.007 | -0.037 | -0.047 |
| 7 both trained (B-it) − 5 Seed-VC trained (B-it) | training, emotion prompts, B-it | all | 28 | -0.138 [-0.371, -0.011] | -0.000 [-0.006, 0.007] | -0.034 [-0.057, -0.013] | -0.032 [-0.055, -0.010] |
| 9 EZ-VC converter + OmniVoice trained − 8 EZ-VC converter, base OmniVoice | training, emotion prompts, EZ-VC | hi | 14 | -0.005 | 0.001 | -0.001 | -0.025 |
| 9 EZ-VC converter + OmniVoice trained − 8 EZ-VC converter, base OmniVoice | training, emotion prompts, EZ-VC | ta | 14 | -0.033 | -0.005 | -0.025 | -0.032 |
| 9 EZ-VC converter + OmniVoice trained − 8 EZ-VC converter, base OmniVoice | training, emotion prompts, EZ-VC | all | 28 | -0.019 [-0.045, 0.003] | -0.002 [-0.009, 0.005] | -0.013 [-0.037, 0.010] | -0.029 [-0.050, -0.007] |
| 2 zero-shot cascade, emotion prompts − 1 zero-shot OmniVoice (no cascade) | zero-shot cascade (emotion prompts) vs no cascade | hi | 14 | -0.012 | 0.006 | -0.036 | 0.042 |
| 2 zero-shot cascade, emotion prompts − 1 zero-shot OmniVoice (no cascade) | zero-shot cascade (emotion prompts) vs no cascade | ta | 14 | 0.032 | -0.005 | -0.025 | 0.027 |
| 2 zero-shot cascade, emotion prompts − 1 zero-shot OmniVoice (no cascade) | zero-shot cascade (emotion prompts) vs no cascade | all | 28 | 0.010 [-0.010, 0.034] | 0.001 [-0.010, 0.013] | -0.031 [-0.055, -0.006] | 0.035 [0.015, 0.055] |


### CER by emotion (n = 4 per cell: 2 languages × 2 enrollees — indicative only)

| system | neutral | happy | sad | angry | fearful | surprised | disgusted |
|---|---|---|---|---|---|---|---|
| 1 zero-shot OmniVoice (no cascade) | 0.091 | 0.049 | 0.173 | 0.03 | 0.072 | 0.057 | 0.064 |
| 2 zero-shot cascade, emotion prompts | 0.058 | 0.059 | 0.218 | 0.069 | 0.059 | 0.096 | 0.048 |
| 3 OmniVoice trained (soft prompts, emotion) | 0.065 | 0.069 | 0.176 | 0.029 | 0.087 | 0.068 | 0.051 |
| 4 Seed-VC trained (B-ws) | 0.064 | 0.051 | 0.172 | 0.197 | 0.09 | 0.052 | 0.041 |
| 5 Seed-VC trained (B-it) | 0.188 | 0.06 | 0.952 | 0.073 | 0.067 | 0.076 | 0.064 |
| 6 both trained (B-ws) | 0.075 | 0.061 | 0.209 | 0.055 | 0.054 | 0.043 | 0.048 |
| 7 both trained (B-it) | 0.072 | 0.039 | 0.187 | 0.066 | 0.062 | 0.051 | 0.041 |
| 8 EZ-VC converter, base OmniVoice | 0.133 | 0.09 | 0.185 | 0.11 | 0.08 | 0.172 | 0.051 |
| 9 EZ-VC converter + OmniVoice trained | 0.06 | 0.067 | 0.208 | 0.041 | 0.068 | 0.177 | 0.069 |

### ECAPA to the enrollment by emotion (n = 4 per cell)

| system | neutral | happy | sad | angry | fearful | surprised | disgusted |
|---|---|---|---|---|---|---|---|
| 1 zero-shot OmniVoice (no cascade) | 0.638 | 0.755 | 0.804 | 0.801 | 0.774 | 0.763 | 0.756 |
| 2 zero-shot cascade, emotion prompts | 0.666 | 0.723 | 0.747 | 0.713 | 0.785 | 0.709 | 0.733 |
| 3 OmniVoice trained (soft prompts, emotion) | 0.617 | 0.718 | 0.756 | 0.703 | 0.748 | 0.746 | 0.698 |
| 4 Seed-VC trained (B-ws) | 0.678 | 0.712 | 0.734 | 0.743 | 0.761 | 0.722 | 0.752 |
| 5 Seed-VC trained (B-it) | 0.658 | 0.732 | 0.736 | 0.757 | 0.747 | 0.739 | 0.773 |
| 6 both trained (B-ws) | 0.625 | 0.657 | 0.746 | 0.712 | 0.714 | 0.717 | 0.725 |
| 7 both trained (B-it) | 0.593 | 0.719 | 0.741 | 0.704 | 0.739 | 0.715 | 0.697 |
| 8 EZ-VC converter, base OmniVoice | 0.624 | 0.697 | 0.719 | 0.753 | 0.76 | 0.766 | 0.732 |
| 9 EZ-VC converter + OmniVoice trained | 0.619 | 0.688 | 0.756 | 0.694 | 0.752 | 0.727 | 0.724 |

## 2. Eval set v4, all 360 items (12 speakers × hi/ta/en targets × 10 sentences)

Systems scored on all 360: 2 zero-shot cascade, emotion prompts, 3 OmniVoice trained (soft prompts, emotion), 4 Seed-VC trained (B-ws), 5 Seed-VC trained (B-it), 6 both trained (B-ws), 7 both trained (B-it). English targets have no Rasa voice, so their 'emotion' prompts are the plain Svarah prompts.

Per system × target language (n = 120 each):

| system | tgt | n | cer | sim | ecapa | ecapa_nat | lid_tgt |
|---|---|---|---|---|---|---|---|
| 2 zero-shot cascade, emotion prompts | en | 120 | 0.010 [0.005, 0.015] | 0.957 [0.953, 0.962] | 0.756 [0.746, 0.767] | 0.224 | 0.129 |
| 2 zero-shot cascade, emotion prompts | hi | 120 | 0.091 [0.078, 0.107] | 0.953 [0.948, 0.957] | 0.719 [0.706, 0.732] | 0.235 | 0.793 |
| 2 zero-shot cascade, emotion prompts | ta | 120 | 0.143 [0.121, 0.165] | 0.949 [0.943, 0.955] | 0.691 [0.676, 0.705] | 0.263 | 0.922 |
| 3 OmniVoice trained (soft prompts, emotion) | en | 120 | 0.013 [0.007, 0.019] | 0.955 [0.951, 0.960] | 0.732 [0.717, 0.745] | 0.208 | 0.109 |
| 3 OmniVoice trained (soft prompts, emotion) | hi | 120 | 0.100 [0.085, 0.114] | 0.957 [0.953, 0.960] | 0.700 [0.683, 0.714] | 0.209 | 0.809 |
| 3 OmniVoice trained (soft prompts, emotion) | ta | 120 | 0.136 [0.116, 0.157] | 0.947 [0.942, 0.953] | 0.663 [0.648, 0.679] | 0.236 | 0.925 |
| 4 Seed-VC trained (B-ws) | en | 120 | 0.013 [0.006, 0.021] | 0.954 [0.948, 0.959] | 0.751 [0.739, 0.761] | 0.252 | 0.127 |
| 4 Seed-VC trained (B-ws) | hi | 120 | 0.089 [0.075, 0.104] | 0.952 [0.948, 0.956] | 0.734 [0.721, 0.746] | 0.240 | 0.858 |
| 4 Seed-VC trained (B-ws) | ta | 120 | 0.122 [0.105, 0.141] | 0.947 [0.941, 0.953] | 0.692 [0.675, 0.707] | 0.273 | 0.961 |
| 5 Seed-VC trained (B-it) | en | 120 | 0.018 [0.010, 0.027] | 0.955 [0.950, 0.960] | 0.730 [0.718, 0.742] | 0.214 | 0.089 |
| 5 Seed-VC trained (B-it) | hi | 120 | 0.101 [0.087, 0.116] | 0.950 [0.945, 0.955] | 0.712 [0.699, 0.726] | 0.236 | 0.823 |
| 5 Seed-VC trained (B-it) | ta | 120 | 0.159 [0.136, 0.184] | 0.950 [0.944, 0.956] | 0.705 [0.691, 0.719] | 0.243 | 0.936 |
| 6 both trained (B-ws) | en | 120 | 0.011 [0.005, 0.017] | 0.952 [0.946, 0.957] | 0.731 [0.717, 0.743] | 0.249 | 0.112 |
| 6 both trained (B-ws) | hi | 120 | 0.092 [0.080, 0.104] | 0.956 [0.952, 0.960] | 0.709 [0.693, 0.724] | 0.210 | 0.835 |
| 6 both trained (B-ws) | ta | 120 | 0.136 [0.114, 0.161] | 0.948 [0.942, 0.954] | 0.664 [0.648, 0.681] | 0.247 | 0.955 |
| 7 both trained (B-it) | en | 120 | 0.013 [0.007, 0.021] | 0.958 [0.953, 0.962] | 0.718 [0.703, 0.730] | 0.207 | 0.098 |
| 7 both trained (B-it) | hi | 120 | 0.101 [0.084, 0.117] | 0.954 [0.950, 0.958] | 0.703 [0.688, 0.717] | 0.207 | 0.814 |
| 7 both trained (B-it) | ta | 120 | 0.142 [0.121, 0.166] | 0.945 [0.939, 0.951] | 0.661 [0.646, 0.676] | 0.235 | 0.909 |

### Paired differences, all 360 items

Negative ΔCER / Δecapa_nat and positive Δsim / Δecapa are improvements.

| comparison | what | tgt | n | Δcer | Δsim | Δecapa | Δecapa_nat |
|---|---|---|---|---|---|---|---|
| 3 OmniVoice trained (soft prompts, emotion) − 2 zero-shot cascade, emotion prompts | training (soft prompts), emotion prompts, base Seed-VC | hi | 120 | 0.009 [-0.010, 0.026] | 0.004 [0.000, 0.008] | -0.019 [-0.033, -0.005] | -0.026 [-0.039, -0.014] |
| 3 OmniVoice trained (soft prompts, emotion) − 2 zero-shot cascade, emotion prompts | training (soft prompts), emotion prompts, base Seed-VC | ta | 120 | -0.007 [-0.026, 0.011] | -0.002 [-0.006, 0.003] | -0.028 [-0.043, -0.012] | -0.027 [-0.039, -0.014] |
| 3 OmniVoice trained (soft prompts, emotion) − 2 zero-shot cascade, emotion prompts | training (soft prompts), emotion prompts, base Seed-VC | en | 120 | 0.003 [-0.003, 0.009] | -0.002 [-0.004, 0.001] | -0.025 [-0.035, -0.015] | -0.016 [-0.026, -0.007] |
| 3 OmniVoice trained (soft prompts, emotion) − 2 zero-shot cascade, emotion prompts | training (soft prompts), emotion prompts, base Seed-VC | all | 360 | 0.001 [-0.007, 0.010] | 0.000 [-0.002, 0.003] | -0.024 [-0.032, -0.016] | -0.023 [-0.030, -0.016] |
| 6 both trained (B-ws) − 4 Seed-VC trained (B-ws) | training, emotion prompts, B-ws | hi | 120 | 0.004 [-0.013, 0.019] | 0.004 [0.001, 0.008] | -0.025 [-0.040, -0.012] | -0.030 [-0.043, -0.018] |
| 6 both trained (B-ws) − 4 Seed-VC trained (B-ws) | training, emotion prompts, B-ws | ta | 120 | 0.015 [-0.000, 0.032] | 0.001 [-0.002, 0.005] | -0.027 [-0.041, -0.015] | -0.026 [-0.039, -0.014] |
| 6 both trained (B-ws) − 4 Seed-VC trained (B-ws) | training, emotion prompts, B-ws | en | 120 | -0.002 [-0.008, 0.004] | -0.002 [-0.005, 0.001] | -0.020 [-0.028, -0.012] | -0.004 [-0.014, 0.005] |
| 6 both trained (B-ws) − 4 Seed-VC trained (B-ws) | training, emotion prompts, B-ws | all | 360 | 0.005 [-0.002, 0.013] | 0.001 [-0.001, 0.003] | -0.024 [-0.031, -0.017] | -0.020 [-0.027, -0.013] |
| 7 both trained (B-it) − 5 Seed-VC trained (B-it) | training, emotion prompts, B-it | hi | 120 | 0.000 [-0.020, 0.019] | 0.004 [0.000, 0.008] | -0.009 [-0.022, 0.003] | -0.029 [-0.040, -0.018] |
| 7 both trained (B-it) − 5 Seed-VC trained (B-it) | training, emotion prompts, B-it | ta | 120 | -0.017 [-0.037, 0.004] | -0.004 [-0.008, -0.001] | -0.044 [-0.058, -0.031] | -0.008 [-0.020, 0.005] |
| 7 both trained (B-it) − 5 Seed-VC trained (B-it) | training, emotion prompts, B-it | en | 120 | -0.004 [-0.013, 0.004] | 0.003 [-0.000, 0.006] | -0.013 [-0.020, -0.006] | -0.008 [-0.017, 0.000] |
| 7 both trained (B-it) − 5 Seed-VC trained (B-it) | training, emotion prompts, B-it | all | 360 | -0.007 [-0.017, 0.002] | 0.001 [-0.001, 0.003] | -0.022 [-0.029, -0.015] | -0.015 [-0.022, -0.008] |


### Hindi / Tamil targets split by the sentence's Qwen emotion label

| system | label | n | cer | sim | ecapa | ecapa_nat | lid_tgt |
|---|---|---|---|---|---|---|---|
| 2 zero-shot cascade, emotion prompts | neutral (Qwen) | 168 | 0.114 [0.096, 0.130] | 0.952 [0.948, 0.956] | 0.707 [0.696, 0.719] | 0.253 | 0.884 |
| 2 zero-shot cascade, emotion prompts | non-neutral (Qwen) | 72 | 0.124 [0.103, 0.145] | 0.947 [0.940, 0.954] | 0.699 [0.681, 0.717] | 0.240 | 0.796 |
| 3 OmniVoice trained (soft prompts, emotion) | neutral (Qwen) | 168 | 0.116 [0.101, 0.132] | 0.951 [0.947, 0.955] | 0.692 [0.680, 0.704] | 0.230 | 0.892 |
| 3 OmniVoice trained (soft prompts, emotion) | non-neutral (Qwen) | 72 | 0.121 [0.103, 0.140] | 0.953 [0.948, 0.959] | 0.656 [0.632, 0.678] | 0.206 | 0.808 |
| 4 Seed-VC trained (B-ws) | neutral (Qwen) | 168 | 0.107 [0.092, 0.124] | 0.951 [0.946, 0.955] | 0.714 [0.700, 0.726] | 0.257 | 0.935 |
| 4 Seed-VC trained (B-ws) | non-neutral (Qwen) | 72 | 0.101 [0.086, 0.117] | 0.946 [0.940, 0.953] | 0.711 [0.694, 0.728] | 0.257 | 0.850 |
| 5 Seed-VC trained (B-it) | neutral (Qwen) | 168 | 0.133 [0.115, 0.151] | 0.951 [0.947, 0.956] | 0.714 [0.702, 0.725] | 0.243 | 0.902 |
| 5 Seed-VC trained (B-it) | non-neutral (Qwen) | 72 | 0.124 [0.102, 0.145] | 0.947 [0.939, 0.955] | 0.696 [0.677, 0.717] | 0.231 | 0.827 |
| 6 both trained (B-ws) | neutral (Qwen) | 168 | 0.114 [0.099, 0.131] | 0.953 [0.948, 0.957] | 0.692 [0.679, 0.704] | 0.233 | 0.927 |
| 6 both trained (B-ws) | non-neutral (Qwen) | 72 | 0.114 [0.095, 0.135] | 0.951 [0.946, 0.957] | 0.673 [0.652, 0.695] | 0.218 | 0.821 |
| 7 both trained (B-it) | neutral (Qwen) | 168 | 0.127 [0.109, 0.145] | 0.950 [0.946, 0.954] | 0.686 [0.672, 0.699] | 0.228 | 0.887 |
| 7 both trained (B-it) | non-neutral (Qwen) | 72 | 0.109 [0.090, 0.129] | 0.950 [0.945, 0.956] | 0.672 [0.653, 0.692] | 0.204 | 0.802 |


## 3. Listening subset of v4 (45 items: 5 per direction), every system on the page

Includes the systems not run on all 360 (zero-shot OmniVoice, EZ-VC). n = 15 per target language: indicative only.

| system | tgt | n | cer | sim | ecapa | ecapa_nat | lid_tgt |
|---|---|---|---|---|---|---|---|
| 1 zero-shot OmniVoice (no cascade) | en | 15 | 0.005 | 0.960 | 0.779 | 0.191 | 0.219 |
| 1 zero-shot OmniVoice (no cascade) | hi | 15 | 0.133 | 0.963 | 0.756 | 0.184 | 0.807 |
| 1 zero-shot OmniVoice (no cascade) | ta | 15 | 0.077 | 0.969 | 0.789 | 0.256 | 0.987 |
| 2 zero-shot cascade, emotion prompts | en | 15 | 0.011 | 0.958 | 0.760 | 0.214 | 0.183 |
| 2 zero-shot cascade, emotion prompts | hi | 15 | 0.115 | 0.961 | 0.748 | 0.269 | 0.770 |
| 2 zero-shot cascade, emotion prompts | ta | 15 | 0.078 | 0.963 | 0.709 | 0.331 | 0.999 |
| 3 OmniVoice trained (soft prompts, emotion) | en | 15 | 0.000 | 0.956 | 0.750 | 0.191 | 0.147 |
| 3 OmniVoice trained (soft prompts, emotion) | hi | 15 | 0.115 | 0.961 | 0.692 | 0.218 | 0.797 |
| 3 OmniVoice trained (soft prompts, emotion) | ta | 15 | 0.049 | 0.958 | 0.720 | 0.318 | 0.999 |
| 4 Seed-VC trained (B-ws) | en | 15 | 0.002 | 0.948 | 0.763 | 0.256 | 0.219 |
| 4 Seed-VC trained (B-ws) | hi | 15 | 0.133 | 0.960 | 0.742 | 0.253 | 0.815 |
| 4 Seed-VC trained (B-ws) | ta | 15 | 0.060 | 0.961 | 0.726 | 0.343 | 0.999 |
| 5 Seed-VC trained (B-it) | en | 15 | 0.019 | 0.954 | 0.750 | 0.213 | 0.176 |
| 5 Seed-VC trained (B-it) | hi | 15 | 0.156 | 0.959 | 0.742 | 0.240 | 0.790 |
| 5 Seed-VC trained (B-it) | ta | 15 | 0.124 | 0.962 | 0.732 | 0.313 | 0.954 |
| 6 both trained (B-ws) | en | 15 | 0.004 | 0.947 | 0.749 | 0.234 | 0.169 |
| 6 both trained (B-ws) | hi | 15 | 0.102 | 0.963 | 0.724 | 0.211 | 0.797 |
| 6 both trained (B-ws) | ta | 15 | 0.067 | 0.955 | 0.696 | 0.320 | 0.997 |
| 7 both trained (B-it) | en | 15 | 0.000 | 0.955 | 0.724 | 0.212 | 0.166 |
| 7 both trained (B-it) | hi | 15 | 0.154 | 0.960 | 0.693 | 0.232 | 0.846 |
| 7 both trained (B-it) | ta | 15 | 0.069 | 0.954 | 0.696 | 0.311 | 0.965 |
| 8 EZ-VC converter, base OmniVoice | en | 15 | 0.003 | 0.959 | 0.733 | 0.228 | 0.209 |
| 8 EZ-VC converter, base OmniVoice | hi | 15 | 0.138 | 0.955 | 0.735 | 0.267 | 0.757 |
| 8 EZ-VC converter, base OmniVoice | ta | 15 | 0.068 | 0.963 | 0.710 | 0.326 | 0.999 |
| 9 EZ-VC converter + OmniVoice trained | en | 15 | 0.008 | 0.959 | 0.723 | 0.222 | 0.258 |
| 9 EZ-VC converter + OmniVoice trained | hi | 15 | 0.113 | 0.960 | 0.718 | 0.258 | 0.792 |
| 9 EZ-VC converter + OmniVoice trained | ta | 15 | 0.061 | 0.960 | 0.690 | 0.319 | 0.991 |

| system | n | cer | sim | ecapa | ecapa_nat | lid_tgt |
|---|---|---|---|---|---|---|
| 1 zero-shot OmniVoice (no cascade) | 45 | 0.071 [0.051, 0.097] | 0.964 [0.958, 0.970] | 0.775 [0.753, 0.795] | 0.210 | 0.671 |
| 2 zero-shot cascade, emotion prompts | 45 | 0.068 [0.047, 0.094] | 0.961 [0.954, 0.967] | 0.739 [0.717, 0.759] | 0.272 | 0.651 |
| 3 OmniVoice trained (soft prompts, emotion) | 45 | 0.054 [0.037, 0.072] | 0.958 [0.950, 0.965] | 0.721 [0.689, 0.747] | 0.242 | 0.648 |
| 4 Seed-VC trained (B-ws) | 45 | 0.065 [0.045, 0.088] | 0.957 [0.949, 0.964] | 0.744 [0.722, 0.764] | 0.284 | 0.677 |
| 5 Seed-VC trained (B-it) | 45 | 0.100 [0.068, 0.141] | 0.959 [0.951, 0.965] | 0.741 [0.720, 0.761] | 0.255 | 0.640 |
| 6 both trained (B-ws) | 45 | 0.058 [0.041, 0.075] | 0.955 [0.946, 0.963] | 0.723 [0.702, 0.743] | 0.255 | 0.654 |
| 7 both trained (B-it) | 45 | 0.074 [0.050, 0.105] | 0.957 [0.949, 0.964] | 0.704 [0.677, 0.731] | 0.252 | 0.659 |
| 8 EZ-VC converter, base OmniVoice | 45 | 0.070 [0.046, 0.097] | 0.959 [0.949, 0.966] | 0.726 [0.701, 0.752] | 0.274 | 0.655 |
| 9 EZ-VC converter + OmniVoice trained | 45 | 0.060 [0.045, 0.076] | 0.960 [0.953, 0.966] | 0.710 [0.680, 0.741] | 0.266 | 0.681 |

### Paired differences on the 45 listening items

Negative ΔCER / Δecapa_nat and positive Δsim / Δecapa are improvements.

| comparison | what | tgt | n | Δcer | Δsim | Δecapa | Δecapa_nat |
|---|---|---|---|---|---|---|---|
| 3 OmniVoice trained (soft prompts, emotion) − 2 zero-shot cascade, emotion prompts | training (soft prompts), emotion prompts, base Seed-VC | hi | 15 | 0.000 | -0.000 | -0.056 | -0.052 |
| 3 OmniVoice trained (soft prompts, emotion) − 2 zero-shot cascade, emotion prompts | training (soft prompts), emotion prompts, base Seed-VC | ta | 15 | -0.029 | -0.005 | 0.010 | -0.013 |
| 3 OmniVoice trained (soft prompts, emotion) − 2 zero-shot cascade, emotion prompts | training (soft prompts), emotion prompts, base Seed-VC | en | 15 | -0.011 | -0.002 | -0.010 | -0.024 |
| 3 OmniVoice trained (soft prompts, emotion) − 2 zero-shot cascade, emotion prompts | training (soft prompts), emotion prompts, base Seed-VC | all | 45 | -0.013 [-0.036, 0.007] | -0.002 [-0.008, 0.003] | -0.019 [-0.042, 0.002] | -0.030 [-0.051, -0.009] |
| 6 both trained (B-ws) − 4 Seed-VC trained (B-ws) | training, emotion prompts, B-ws | hi | 15 | -0.031 | 0.003 | -0.018 | -0.042 |
| 6 both trained (B-ws) − 4 Seed-VC trained (B-ws) | training, emotion prompts, B-ws | ta | 15 | 0.007 | -0.007 | -0.030 | -0.023 |
| 6 both trained (B-ws) − 4 Seed-VC trained (B-ws) | training, emotion prompts, B-ws | en | 15 | 0.002 | -0.001 | -0.014 | -0.022 |
| 6 both trained (B-ws) − 4 Seed-VC trained (B-ws) | training, emotion prompts, B-ws | all | 45 | -0.007 [-0.025, 0.010] | -0.002 [-0.006, 0.003] | -0.021 [-0.039, -0.005] | -0.029 [-0.047, -0.011] |
| 7 both trained (B-it) − 5 Seed-VC trained (B-it) | training, emotion prompts, B-it | hi | 15 | -0.002 | 0.001 | -0.049 | -0.008 |
| 7 both trained (B-it) − 5 Seed-VC trained (B-it) | training, emotion prompts, B-it | ta | 15 | -0.055 | -0.008 | -0.036 | -0.002 |
| 7 both trained (B-it) − 5 Seed-VC trained (B-it) | training, emotion prompts, B-it | en | 15 | -0.019 | 0.001 | -0.026 | -0.001 |
| 7 both trained (B-it) − 5 Seed-VC trained (B-it) | training, emotion prompts, B-it | all | 45 | -0.025 [-0.059, 0.006] | -0.002 [-0.007, 0.002] | -0.037 [-0.054, -0.021] | -0.003 [-0.023, 0.015] |
| 9 EZ-VC converter + OmniVoice trained − 8 EZ-VC converter, base OmniVoice | training, emotion prompts, EZ-VC | hi | 15 | -0.025 | 0.005 | -0.016 | -0.009 |
| 9 EZ-VC converter + OmniVoice trained − 8 EZ-VC converter, base OmniVoice | training, emotion prompts, EZ-VC | ta | 15 | -0.007 | -0.003 | -0.020 | -0.007 |
| 9 EZ-VC converter + OmniVoice trained − 8 EZ-VC converter, base OmniVoice | training, emotion prompts, EZ-VC | en | 15 | 0.004 | 0.000 | -0.010 | -0.006 |
| 9 EZ-VC converter + OmniVoice trained − 8 EZ-VC converter, base OmniVoice | training, emotion prompts, EZ-VC | all | 45 | -0.009 [-0.032, 0.010] | 0.001 [-0.004, 0.007] | -0.015 [-0.032, 0.001] | -0.007 [-0.023, 0.009] |
| 2 zero-shot cascade, emotion prompts − 1 zero-shot OmniVoice (no cascade) | zero-shot cascade (emotion prompts) vs no cascade | hi | 15 | -0.018 | -0.002 | -0.008 | 0.085 |
| 2 zero-shot cascade, emotion prompts − 1 zero-shot OmniVoice (no cascade) | zero-shot cascade (emotion prompts) vs no cascade | ta | 15 | 0.001 | -0.006 | -0.080 | 0.075 |
| 2 zero-shot cascade, emotion prompts − 1 zero-shot OmniVoice (no cascade) | zero-shot cascade (emotion prompts) vs no cascade | en | 15 | 0.006 | -0.003 | -0.019 | 0.024 |
| 2 zero-shot cascade, emotion prompts − 1 zero-shot OmniVoice (no cascade) | zero-shot cascade (emotion prompts) vs no cascade | all | 45 | -0.004 [-0.017, 0.009] | -0.004 [-0.009, 0.002] | -0.035 [-0.057, -0.015] | 0.061 [0.031, 0.095] |

## 4. Highest-CER showcase outputs (target text vs what Whisper heard)

_Per-clip examples (dataset sentences and ASR transcripts) removed from this copy._
