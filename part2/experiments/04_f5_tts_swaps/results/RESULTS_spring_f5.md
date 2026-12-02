# Cascade with SPRING_F5 instead of OmniVoice (eval set v4) — results

TTS checkpoint: SPRING_F5 (SPRINGLab/SPRING_F5 @ 898dd2a5, Apache-2.0, its own F5-TTS v1 code; reference not clipped (its 12 s clip bypassed)), its default settings (32 NFE steps, CFG 2, sway -1, speed 1), seeds as every OmniVoice system.

Nothing trained. Systems numbered as in the OmniVoice cascade table (1, 2, 4, 6). Metrics as in eval_omni.py:
CER = whisper-large-v3 (language forced, PS normalisation NFC → lowercase → strip punctuation → collapse whitespace); sim = WavLM-base-plus-sv cosine to the enrollment (the PS speaker metric); ecapa = spkrec-ecapa-voxceleb cosine to the enrollment; sim_nat / ecapa_nat = cosine to the native reference voice of the target language and gender (leakage of the native voice into the output, lower is better); lid_tgt / lid_src = MMS-LID-4017 posterior of the target / enrollment language; dur = output seconds. All objective; no human listening test was run. Means; [95 % bootstrap CI] where n >= 20.

SPRING_F5 lists (Indian) English among its languages.

Per-clip tables are not included in this copy; `summary_*.csv` beside this file are the aggregates.

## Reference prompts (each part cut to <= 7.5 s; cut text = Whisper words)

- 2 zero-shot cascade + SPRING_F5: 36 prompts, 13.2-15.0 s (median 14.5); enrollment part cut in 36, native part cut in 6
- 4 Seed-VC trained (B-ws) + SPRING_F5: 36 prompts, 13.2-15.0 s (median 14.5); enrollment part cut in 36, native part cut in 6
- 4 Seed-VC trained (B-it) + SPRING_F5: 36 prompts, 13.2-15.0 s (median 14.5); enrollment part cut in 36, native part cut in 6
- 6 zero-shot cascade, EZ-VC + SPRING_F5: 36 prompts, 12.7-15.3 s (median 14.4); enrollment part cut in 36, native part cut in 15
- 1 zero-shot IndicF5: the whole enrollment clip (10.3-18.4 s), dataset transcript, not clipped

## Listening subset (45 items: 5 per direction, 15 per target language)

### Per system x target language

| system | tgt | n | cer | sim | ecapa | sim_nat | ecapa_nat | lid_tgt | lid_src | dur |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 zero-shot SPRING_F5 | en | 15 | 0.013 | 0.961 | 0.767 | 0.900 | 0.192 | 0.143 | 0.067 | 5.505 |
| 1 zero-shot SPRING_F5 | hi | 15 | 0.141 | 0.955 | 0.757 | 0.859 | 0.189 | 0.699 | 0.262 | 6.437 |
| 1 zero-shot SPRING_F5 | ta | 15 | 0.081 | 0.963 | 0.769 | 0.886 | 0.270 | 0.930 | 0.333 | 8.490 |
| 2 zero-shot cascade + SPRING_F5 | en | 15 | 0.000 | 0.952 | 0.724 | 0.914 | 0.223 | 0.183 | 0.145 | 5.357 |
| 2 zero-shot cascade + SPRING_F5 | hi | 15 | 0.143 | 0.958 | 0.717 | 0.879 | 0.209 | 0.724 | 0.263 | 6.902 |
| 2 zero-shot cascade + SPRING_F5 | ta | 15 | 0.058 | 0.965 | 0.733 | 0.895 | 0.301 | 1.000 | 0.333 | 10.090 |
| 4 Seed-VC trained (B-ws) + SPRING_F5 | en | 15 | 0.000 | 0.951 | 0.743 | 0.914 | 0.242 | 0.197 | 0.193 | 5.355 |
| 4 Seed-VC trained (B-ws) + SPRING_F5 | hi | 15 | 0.130 | 0.959 | 0.724 | 0.885 | 0.211 | 0.746 | 0.263 | 6.895 |
| 4 Seed-VC trained (B-ws) + SPRING_F5 | ta | 15 | 0.045 | 0.958 | 0.721 | 0.894 | 0.307 | 1.000 | 0.333 | 10.002 |
| 4 Seed-VC trained (B-it) + SPRING_F5 | en | 15 | 0.000 | 0.952 | 0.714 | 0.918 | 0.221 | 0.178 | 0.111 | 5.347 |
| 4 Seed-VC trained (B-it) + SPRING_F5 | hi | 15 | 0.193 | 0.958 | 0.718 | 0.873 | 0.191 | 0.793 | 0.265 | 6.891 |
| 4 Seed-VC trained (B-it) + SPRING_F5 | ta | 15 | 0.059 | 0.960 | 0.718 | 0.897 | 0.287 | 1.000 | 0.333 | 9.879 |
| 6 zero-shot cascade, EZ-VC + SPRING_F5 | en | 15 | 0.019 | 0.957 | 0.717 | 0.912 | 0.232 | 0.135 | 0.118 | 5.521 |
| 6 zero-shot cascade, EZ-VC + SPRING_F5 | hi | 15 | 0.188 | 0.957 | 0.717 | 0.874 | 0.213 | 0.724 | 0.264 | 6.953 |
| 6 zero-shot cascade, EZ-VC + SPRING_F5 | ta | 15 | 0.058 | 0.961 | 0.735 | 0.893 | 0.294 | 0.999 | 0.333 | 10.085 |

### Per system, all targets

| system | n | cer | sim | ecapa | sim_nat | ecapa_nat | lid_tgt | lid_src | dur |
|---|---|---|---|---|---|---|---|---|---|
| 1 zero-shot SPRING_F5 | 45 | 0.078 [0.056, 0.106] | 0.960 [0.953, 0.966] | 0.764 | 0.882 | 0.217 | 0.591 | 0.221 | 6.811 |
| 2 zero-shot cascade + SPRING_F5 | 45 | 0.067 [0.046, 0.093] | 0.958 [0.952, 0.964] | 0.724 | 0.896 | 0.244 | 0.636 | 0.247 | 7.449 |
| 4 Seed-VC trained (B-ws) + SPRING_F5 | 45 | 0.058 [0.040, 0.082] | 0.956 [0.949, 0.962] | 0.729 | 0.897 | 0.253 | 0.648 | 0.263 | 7.417 |
| 4 Seed-VC trained (B-it) + SPRING_F5 | 45 | 0.084 [0.052, 0.122] | 0.956 [0.950, 0.961] | 0.717 | 0.896 | 0.233 | 0.657 | 0.237 | 7.372 |
| 6 zero-shot cascade, EZ-VC + SPRING_F5 | 45 | 0.089 [0.058, 0.124] | 0.958 [0.953, 0.963] | 0.723 | 0.893 | 0.246 | 0.619 | 0.239 | 7.520 |

### SPRING_F5 vs OmniVoice on the same items (same sentences, seeds, conversions)

OmniVoice prompts are the full 17.5-29 s pvc_mix; SPRING_F5 prompts are the 7.5 s-per-part cuts, so the TTS AND the prompt length differ. n = 5 per direction: indicative only.

| system | tgt | n | cer SPRING_F5 | cer OmniVoice | sim SPRING_F5 | sim OmniVoice | ecapa SPRING_F5 | ecapa OmniVoice | ecapa_nat SPRING_F5 | ecapa_nat OmniVoice | lid_tgt SPRING_F5 | lid_tgt OmniVoice |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 zero-shot SPRING_F5 | hi | 15 | 0.141 | 0.133 | 0.955 | 0.963 | 0.757 | 0.756 | 0.189 | 0.184 | 0.699 | 0.807 |
| 1 zero-shot SPRING_F5 | ta | 15 | 0.081 | 0.076 | 0.963 | 0.969 | 0.769 | 0.789 | 0.270 | 0.256 | 0.930 | 0.987 |
| 1 zero-shot SPRING_F5 | en | 15 | 0.013 | 0.005 | 0.961 | 0.960 | 0.767 | 0.779 | 0.192 | 0.191 | 0.143 | 0.219 |
| 1 zero-shot SPRING_F5 | all | 45 | 0.078 | 0.071 | 0.960 | 0.964 | 0.764 | 0.775 | 0.217 | 0.210 | 0.591 | 0.671 |
| 2 zero-shot cascade + SPRING_F5 | hi | 15 | 0.143 | 0.122 | 0.958 | 0.962 | 0.717 | 0.747 | 0.209 | 0.240 | 0.724 | 0.794 |
| 2 zero-shot cascade + SPRING_F5 | ta | 15 | 0.058 | 0.050 | 0.965 | 0.959 | 0.733 | 0.761 | 0.301 | 0.301 | 1.000 | 0.999 |
| 2 zero-shot cascade + SPRING_F5 | en | 15 | 0.000 | 0.005 | 0.952 | 0.959 | 0.724 | 0.783 | 0.223 | 0.223 | 0.183 | 0.226 |
| 2 zero-shot cascade + SPRING_F5 | all | 45 | 0.067 | 0.059 | 0.958 | 0.960 | 0.724 | 0.764 | 0.244 | 0.255 | 0.636 | 0.673 |
| 4 Seed-VC trained (B-ws) + SPRING_F5 | hi | 15 | 0.130 | 0.133 | 0.959 | 0.963 | 0.724 | 0.731 | 0.211 | 0.217 | 0.746 | 0.839 |
| 4 Seed-VC trained (B-ws) + SPRING_F5 | ta | 15 | 0.045 | 0.053 | 0.958 | 0.961 | 0.721 | 0.770 | 0.307 | 0.309 | 1.000 | 1.000 |
| 4 Seed-VC trained (B-ws) + SPRING_F5 | en | 15 | 0.000 | 0.006 | 0.951 | 0.958 | 0.743 | 0.784 | 0.242 | 0.224 | 0.197 | 0.218 |
| 4 Seed-VC trained (B-ws) + SPRING_F5 | all | 45 | 0.058 | 0.064 | 0.956 | 0.961 | 0.729 | 0.762 | 0.253 | 0.250 | 0.648 | 0.685 |
| 4 Seed-VC trained (B-it) + SPRING_F5 | hi | 15 | 0.193 | 0.105 | 0.958 | 0.962 | 0.718 | 0.735 | 0.191 | 0.215 | 0.793 | 0.710 |
| 4 Seed-VC trained (B-it) + SPRING_F5 | ta | 15 | 0.059 | 0.054 | 0.960 | 0.965 | 0.718 | 0.755 | 0.287 | 0.292 | 1.000 | 0.999 |
| 4 Seed-VC trained (B-it) + SPRING_F5 | en | 15 | 0.000 | 0.004 | 0.952 | 0.954 | 0.714 | 0.746 | 0.221 | 0.205 | 0.178 | 0.134 |
| 4 Seed-VC trained (B-it) + SPRING_F5 | all | 45 | 0.084 | 0.054 | 0.956 | 0.961 | 0.717 | 0.745 | 0.233 | 0.237 | 0.657 | 0.615 |
| 6 zero-shot cascade, EZ-VC + SPRING_F5 | hi | 15 | 0.188 | 0.143 | 0.957 | 0.960 | 0.717 | 0.731 | 0.213 | 0.223 | 0.724 | 0.833 |
| 6 zero-shot cascade, EZ-VC + SPRING_F5 | ta | 15 | 0.058 | 0.099 | 0.961 | 0.965 | 0.735 | 0.729 | 0.294 | 0.290 | 0.999 | 0.999 |
| 6 zero-shot cascade, EZ-VC + SPRING_F5 | en | 15 | 0.019 | 0.014 | 0.957 | 0.958 | 0.717 | 0.734 | 0.232 | 0.231 | 0.135 | 0.193 |
| 6 zero-shot cascade, EZ-VC + SPRING_F5 | all | 45 | 0.089 | 0.085 | 0.958 | 0.961 | 0.723 | 0.731 | 0.246 | 0.248 | 0.619 | 0.675 |

### SPRING_F5 vs IndicF5 on the same items (same sentences, seeds, conversions)

Same cut prompts, sentences, seeds and settings: only the checkpoint differs.

| system | tgt | n | cer SPRING_F5 | cer IndicF5 | sim SPRING_F5 | sim IndicF5 | ecapa SPRING_F5 | ecapa IndicF5 | ecapa_nat SPRING_F5 | ecapa_nat IndicF5 | lid_tgt SPRING_F5 | lid_tgt IndicF5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 zero-shot SPRING_F5 | hi | 15 | 0.141 | 0.440 | 0.955 | 0.964 | 0.757 | 0.790 | 0.189 | 0.181 | 0.699 | 0.757 |
| 1 zero-shot SPRING_F5 | ta | 15 | 0.081 | 0.409 | 0.963 | 0.965 | 0.769 | 0.813 | 0.270 | 0.232 | 0.930 | 0.788 |
| 1 zero-shot SPRING_F5 | en | 15 | 0.013 | 0.836 | 0.961 | 0.889 | 0.767 | 0.599 | 0.192 | 0.098 | 0.143 | 0.001 |
| 1 zero-shot SPRING_F5 | all | 45 | 0.078 | 0.562 | 0.960 | 0.939 | 0.764 | 0.734 | 0.217 | 0.170 | 0.591 | 0.515 |
| 2 zero-shot cascade + SPRING_F5 | hi | 15 | 0.143 | 0.148 | 0.958 | 0.959 | 0.717 | 0.738 | 0.209 | 0.228 | 0.724 | 0.777 |
| 2 zero-shot cascade + SPRING_F5 | ta | 15 | 0.058 | 0.126 | 0.965 | 0.962 | 0.733 | 0.769 | 0.301 | 0.281 | 1.000 | 0.999 |
| 2 zero-shot cascade + SPRING_F5 | en | 15 | 0.000 | 0.760 | 0.952 | 0.950 | 0.724 | 0.694 | 0.223 | 0.183 | 0.183 | 0.001 |
| 2 zero-shot cascade + SPRING_F5 | all | 45 | 0.067 | 0.345 | 0.958 | 0.957 | 0.724 | 0.734 | 0.244 | 0.231 | 0.636 | 0.593 |
| 4 Seed-VC trained (B-ws) + SPRING_F5 | hi | 15 | 0.130 | 0.178 | 0.959 | 0.963 | 0.724 | 0.752 | 0.211 | 0.217 | 0.746 | 0.804 |
| 4 Seed-VC trained (B-ws) + SPRING_F5 | ta | 15 | 0.045 | 0.128 | 0.958 | 0.963 | 0.721 | 0.763 | 0.307 | 0.280 | 1.000 | 0.999 |
| 4 Seed-VC trained (B-ws) + SPRING_F5 | en | 15 | 0.000 | 0.767 | 0.951 | 0.949 | 0.743 | 0.729 | 0.242 | 0.215 | 0.197 | 0.000 |
| 4 Seed-VC trained (B-ws) + SPRING_F5 | all | 45 | 0.058 | 0.357 | 0.956 | 0.958 | 0.729 | 0.748 | 0.253 | 0.237 | 0.648 | 0.601 |
| 4 Seed-VC trained (B-it) + SPRING_F5 | hi | 15 | 0.193 | 0.145 | 0.958 | 0.955 | 0.718 | 0.736 | 0.191 | 0.211 | 0.793 | 0.829 |
| 4 Seed-VC trained (B-it) + SPRING_F5 | ta | 15 | 0.059 | 0.134 | 0.960 | 0.963 | 0.718 | 0.770 | 0.287 | 0.272 | 1.000 | 0.999 |
| 4 Seed-VC trained (B-it) + SPRING_F5 | en | 15 | 0.000 | 0.786 | 0.952 | 0.952 | 0.714 | 0.698 | 0.221 | 0.198 | 0.178 | 0.001 |
| 4 Seed-VC trained (B-it) + SPRING_F5 | all | 45 | 0.084 | 0.355 | 0.956 | 0.957 | 0.717 | 0.735 | 0.233 | 0.227 | 0.657 | 0.610 |
| 6 zero-shot cascade, EZ-VC + SPRING_F5 | hi | 15 | 0.188 | 0.153 | 0.957 | 0.959 | 0.717 | 0.721 | 0.213 | 0.193 | 0.724 | 0.767 |
| 6 zero-shot cascade, EZ-VC + SPRING_F5 | ta | 15 | 0.058 | 0.091 | 0.961 | 0.962 | 0.735 | 0.744 | 0.294 | 0.283 | 0.999 | 0.952 |
| 6 zero-shot cascade, EZ-VC + SPRING_F5 | en | 15 | 0.019 | 0.801 | 0.957 | 0.945 | 0.717 | 0.682 | 0.232 | 0.198 | 0.135 | 0.000 |
| 6 zero-shot cascade, EZ-VC + SPRING_F5 | all | 45 | 0.089 | 0.348 | 0.958 | 0.955 | 0.723 | 0.716 | 0.246 | 0.224 | 0.619 | 0.573 |

### Per direction (CER / sim)

| system | cer hi→en | cer ta→en | cer en→en | cer hi→hi | cer ta→hi | cer en→hi | cer hi→ta | cer ta→ta | cer en→ta | sim hi→en | sim ta→en | sim en→en | sim hi→hi | sim ta→hi | sim en→hi | sim hi→ta | sim ta→ta | sim en→ta |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 zero-shot SPRING_F5 | 0.027 | 0.0 | 0.012 | 0.149 | 0.152 | 0.122 | 0.096 | 0.09 | 0.056 | 0.957 | 0.949 | 0.977 | 0.948 | 0.958 | 0.96 | 0.967 | 0.965 | 0.958 |
| 2 zero-shot cascade + SPRING_F5 | 0.0 | 0.0 | 0.0 | 0.148 | 0.161 | 0.12 | 0.07 | 0.055 | 0.05 | 0.949 | 0.939 | 0.969 | 0.958 | 0.959 | 0.956 | 0.962 | 0.967 | 0.967 |
| 4 Seed-VC trained (B-ws) + SPRING_F5 | 0.0 | 0.0 | 0.0 | 0.116 | 0.153 | 0.12 | 0.044 | 0.052 | 0.038 | 0.943 | 0.943 | 0.966 | 0.963 | 0.961 | 0.952 | 0.957 | 0.963 | 0.955 |
| 4 Seed-VC trained (B-it) + SPRING_F5 | 0.0 | 0.0 | 0.0 | 0.089 | 0.304 | 0.187 | 0.088 | 0.053 | 0.036 | 0.948 | 0.947 | 0.96 | 0.958 | 0.963 | 0.953 | 0.959 | 0.965 | 0.955 |
| 6 zero-shot cascade, EZ-VC + SPRING_F5 | 0.012 | 0.034 | 0.012 | 0.159 | 0.244 | 0.161 | 0.083 | 0.056 | 0.036 | 0.951 | 0.956 | 0.964 | 0.96 | 0.961 | 0.949 | 0.959 | 0.969 | 0.954 |

### Highest-CER outputs (target text vs Whisper hypothesis)

_Per-clip examples (dataset sentences and ASR transcripts) removed from this copy._

## All v4 items (360: 40 per direction, 120 per target language)

_not run yet_

