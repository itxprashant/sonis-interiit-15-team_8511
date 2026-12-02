# Cascade with Dhee-IndicF5 instead of OmniVoice (eval set v4) — results

TTS checkpoint: Dhee-IndicF5 (dheeyantra/dhee-indic-f5 @ b169ad1a, CC-BY-NC-4.0), its default settings (32 NFE steps, CFG 2, sway -1, speed 1), seeds as every OmniVoice system.

Nothing trained. Systems numbered as in the OmniVoice cascade table (1, 2, 4, 6). Metrics as in eval_omni.py:
CER = whisper-large-v3 (language forced, PS normalisation NFC → lowercase → strip punctuation → collapse whitespace); sim = WavLM-base-plus-sv cosine to the enrollment (the PS speaker metric); ecapa = spkrec-ecapa-voxceleb cosine to the enrollment; sim_nat / ecapa_nat = cosine to the native reference voice of the target language and gender (leakage of the native voice into the output, lower is better); lid_tgt / lid_src = MMS-LID-4017 posterior of the target / enrollment language; dur = output seconds. All objective; no human listening test was run. Means; [95 % bootstrap CI] where n >= 20.

Dhee-IndicF5 lists Indian English among its languages.

Per-clip tables are not included in this copy; `summary_*.csv` beside this file are the aggregates.

## Reference prompts (each part cut to <= 7.5 s; cut text = Whisper words)

- 2 zero-shot cascade + Dhee-IndicF5: 36 prompts, 13.2-15.0 s (median 14.5); enrollment part cut in 36, native part cut in 6
- 4 Seed-VC trained (B-ws) + Dhee-IndicF5: 36 prompts, 13.2-15.0 s (median 14.5); enrollment part cut in 36, native part cut in 6
- 4 Seed-VC trained (B-it) + Dhee-IndicF5: 36 prompts, 13.2-15.0 s (median 14.5); enrollment part cut in 36, native part cut in 6
- 6 zero-shot cascade, EZ-VC + Dhee-IndicF5: 36 prompts, 12.7-15.3 s (median 14.4); enrollment part cut in 36, native part cut in 15
- 1 zero-shot IndicF5: the whole enrollment clip (10.3-18.4 s), dataset transcript, not clipped

## Listening subset (45 items: 5 per direction, 15 per target language)

### Per system x target language

| system | tgt | n | cer | sim | ecapa | sim_nat | ecapa_nat | lid_tgt | lid_src | dur |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 zero-shot Dhee-IndicF5 | en | 15 | 0.509 | 0.936 | 0.657 | 0.887 | 0.174 | 0.161 | 0.101 | 3.366 |
| 1 zero-shot Dhee-IndicF5 | hi | 15 | 0.556 | 0.955 | 0.728 | 0.893 | 0.204 | 0.677 | 0.265 | 10.728 |
| 1 zero-shot Dhee-IndicF5 | ta | 15 | 0.574 | 0.967 | 0.762 | 0.918 | 0.294 | 0.849 | 0.328 | 14.729 |
| 2 zero-shot cascade + Dhee-IndicF5 | en | 15 | 0.375 | 0.954 | 0.702 | 0.920 | 0.213 | 0.114 | 0.120 | 3.841 |
| 2 zero-shot cascade + Dhee-IndicF5 | hi | 15 | 0.131 | 0.956 | 0.702 | 0.894 | 0.257 | 0.776 | 0.266 | 8.260 |
| 2 zero-shot cascade + Dhee-IndicF5 | ta | 15 | 0.118 | 0.957 | 0.726 | 0.922 | 0.333 | 0.999 | 0.333 | 12.251 |
| 4 Seed-VC trained (B-ws) + Dhee-IndicF5 | en | 15 | 0.329 | 0.952 | 0.710 | 0.918 | 0.246 | 0.140 | 0.120 | 3.839 |
| 4 Seed-VC trained (B-ws) + Dhee-IndicF5 | hi | 15 | 0.172 | 0.959 | 0.718 | 0.894 | 0.241 | 0.835 | 0.264 | 8.228 |
| 4 Seed-VC trained (B-ws) + Dhee-IndicF5 | ta | 15 | 0.152 | 0.959 | 0.728 | 0.924 | 0.316 | 0.999 | 0.333 | 12.330 |
| 4 Seed-VC trained (B-it) + Dhee-IndicF5 | en | 15 | 0.374 | 0.946 | 0.673 | 0.903 | 0.206 | 0.128 | 0.107 | 3.838 |
| 4 Seed-VC trained (B-it) + Dhee-IndicF5 | hi | 15 | 0.190 | 0.952 | 0.708 | 0.882 | 0.226 | 0.843 | 0.265 | 8.302 |
| 4 Seed-VC trained (B-it) + Dhee-IndicF5 | ta | 15 | 0.124 | 0.963 | 0.731 | 0.923 | 0.303 | 0.998 | 0.333 | 11.897 |
| 6 zero-shot cascade, EZ-VC + Dhee-IndicF5 | en | 15 | 0.387 | 0.945 | 0.644 | 0.917 | 0.220 | 0.137 | 0.059 | 3.924 |
| 6 zero-shot cascade, EZ-VC + Dhee-IndicF5 | hi | 15 | 0.152 | 0.957 | 0.678 | 0.885 | 0.213 | 0.805 | 0.266 | 8.175 |
| 6 zero-shot cascade, EZ-VC + Dhee-IndicF5 | ta | 15 | 0.153 | 0.963 | 0.717 | 0.923 | 0.327 | 0.942 | 0.276 | 12.354 |

### Per system, all targets

| system | n | cer | sim | ecapa | sim_nat | ecapa_nat | lid_tgt | lid_src | dur |
|---|---|---|---|---|---|---|---|---|---|
| 1 zero-shot Dhee-IndicF5 | 45 | 0.546 [0.393, 0.709] | 0.953 [0.940, 0.962] | 0.716 | 0.899 | 0.224 | 0.562 | 0.231 | 9.608 |
| 2 zero-shot cascade + Dhee-IndicF5 | 45 | 0.208 [0.149, 0.271] | 0.955 [0.949, 0.962] | 0.710 | 0.912 | 0.268 | 0.630 | 0.239 | 8.117 |
| 4 Seed-VC trained (B-ws) + Dhee-IndicF5 | 45 | 0.218 [0.165, 0.277] | 0.956 [0.949, 0.963] | 0.719 | 0.912 | 0.268 | 0.658 | 0.239 | 8.132 |
| 4 Seed-VC trained (B-it) + Dhee-IndicF5 | 45 | 0.229 [0.172, 0.300] | 0.954 [0.946, 0.960] | 0.704 | 0.903 | 0.245 | 0.657 | 0.235 | 8.012 |
| 6 zero-shot cascade, EZ-VC + Dhee-IndicF5 | 45 | 0.231 [0.168, 0.302] | 0.955 [0.948, 0.962] | 0.679 | 0.909 | 0.254 | 0.628 | 0.200 | 8.151 |

### Dhee-IndicF5 vs OmniVoice on the same items (same sentences, seeds, conversions)

OmniVoice prompts are the full 17.5-29 s pvc_mix; Dhee-IndicF5 prompts are the 7.5 s-per-part cuts, so the TTS AND the prompt length differ. n = 5 per direction: indicative only.

| system | tgt | n | cer Dhee-IndicF5 | cer OmniVoice | sim Dhee-IndicF5 | sim OmniVoice | ecapa Dhee-IndicF5 | ecapa OmniVoice | ecapa_nat Dhee-IndicF5 | ecapa_nat OmniVoice | lid_tgt Dhee-IndicF5 | lid_tgt OmniVoice |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 zero-shot Dhee-IndicF5 | hi | 15 | 0.556 | 0.133 | 0.955 | 0.963 | 0.728 | 0.756 | 0.204 | 0.184 | 0.677 | 0.807 |
| 1 zero-shot Dhee-IndicF5 | ta | 15 | 0.574 | 0.076 | 0.967 | 0.969 | 0.762 | 0.789 | 0.294 | 0.256 | 0.849 | 0.987 |
| 1 zero-shot Dhee-IndicF5 | en | 15 | 0.509 | 0.005 | 0.936 | 0.960 | 0.657 | 0.779 | 0.174 | 0.191 | 0.161 | 0.219 |
| 1 zero-shot Dhee-IndicF5 | all | 45 | 0.546 | 0.071 | 0.953 | 0.964 | 0.716 | 0.775 | 0.224 | 0.210 | 0.562 | 0.671 |
| 2 zero-shot cascade + Dhee-IndicF5 | hi | 15 | 0.131 | 0.122 | 0.956 | 0.962 | 0.702 | 0.747 | 0.257 | 0.240 | 0.776 | 0.794 |
| 2 zero-shot cascade + Dhee-IndicF5 | ta | 15 | 0.118 | 0.050 | 0.957 | 0.959 | 0.726 | 0.761 | 0.333 | 0.301 | 0.999 | 0.999 |
| 2 zero-shot cascade + Dhee-IndicF5 | en | 15 | 0.375 | 0.005 | 0.954 | 0.959 | 0.702 | 0.783 | 0.213 | 0.223 | 0.114 | 0.226 |
| 2 zero-shot cascade + Dhee-IndicF5 | all | 45 | 0.208 | 0.059 | 0.955 | 0.960 | 0.710 | 0.764 | 0.268 | 0.255 | 0.630 | 0.673 |
| 4 Seed-VC trained (B-ws) + Dhee-IndicF5 | hi | 15 | 0.172 | 0.133 | 0.959 | 0.963 | 0.718 | 0.731 | 0.241 | 0.217 | 0.835 | 0.839 |
| 4 Seed-VC trained (B-ws) + Dhee-IndicF5 | ta | 15 | 0.152 | 0.053 | 0.959 | 0.961 | 0.728 | 0.770 | 0.316 | 0.309 | 0.999 | 1.000 |
| 4 Seed-VC trained (B-ws) + Dhee-IndicF5 | en | 15 | 0.329 | 0.006 | 0.952 | 0.958 | 0.710 | 0.784 | 0.246 | 0.224 | 0.140 | 0.218 |
| 4 Seed-VC trained (B-ws) + Dhee-IndicF5 | all | 45 | 0.218 | 0.064 | 0.956 | 0.961 | 0.719 | 0.762 | 0.268 | 0.250 | 0.658 | 0.685 |
| 4 Seed-VC trained (B-it) + Dhee-IndicF5 | hi | 15 | 0.190 | 0.105 | 0.952 | 0.962 | 0.708 | 0.735 | 0.226 | 0.215 | 0.843 | 0.710 |
| 4 Seed-VC trained (B-it) + Dhee-IndicF5 | ta | 15 | 0.124 | 0.054 | 0.963 | 0.965 | 0.731 | 0.755 | 0.303 | 0.292 | 0.998 | 0.999 |
| 4 Seed-VC trained (B-it) + Dhee-IndicF5 | en | 15 | 0.374 | 0.004 | 0.946 | 0.954 | 0.673 | 0.746 | 0.206 | 0.205 | 0.128 | 0.134 |
| 4 Seed-VC trained (B-it) + Dhee-IndicF5 | all | 45 | 0.229 | 0.054 | 0.954 | 0.961 | 0.704 | 0.745 | 0.245 | 0.237 | 0.657 | 0.615 |
| 6 zero-shot cascade, EZ-VC + Dhee-IndicF5 | hi | 15 | 0.152 | 0.143 | 0.957 | 0.960 | 0.678 | 0.731 | 0.213 | 0.223 | 0.805 | 0.833 |
| 6 zero-shot cascade, EZ-VC + Dhee-IndicF5 | ta | 15 | 0.153 | 0.099 | 0.963 | 0.965 | 0.717 | 0.729 | 0.327 | 0.290 | 0.942 | 0.999 |
| 6 zero-shot cascade, EZ-VC + Dhee-IndicF5 | en | 15 | 0.387 | 0.014 | 0.945 | 0.958 | 0.644 | 0.734 | 0.220 | 0.231 | 0.137 | 0.193 |
| 6 zero-shot cascade, EZ-VC + Dhee-IndicF5 | all | 45 | 0.231 | 0.085 | 0.955 | 0.961 | 0.679 | 0.731 | 0.254 | 0.248 | 0.628 | 0.675 |

### Dhee-IndicF5 vs IndicF5 on the same items (same sentences, seeds, conversions)

Same cut prompts, sentences, seeds and settings: only the checkpoint differs.

| system | tgt | n | cer Dhee-IndicF5 | cer IndicF5 | sim Dhee-IndicF5 | sim IndicF5 | ecapa Dhee-IndicF5 | ecapa IndicF5 | ecapa_nat Dhee-IndicF5 | ecapa_nat IndicF5 | lid_tgt Dhee-IndicF5 | lid_tgt IndicF5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 zero-shot Dhee-IndicF5 | hi | 15 | 0.556 | 0.440 | 0.955 | 0.964 | 0.728 | 0.790 | 0.204 | 0.181 | 0.677 | 0.757 |
| 1 zero-shot Dhee-IndicF5 | ta | 15 | 0.574 | 0.409 | 0.967 | 0.965 | 0.762 | 0.813 | 0.294 | 0.232 | 0.849 | 0.788 |
| 1 zero-shot Dhee-IndicF5 | en | 15 | 0.509 | 0.836 | 0.936 | 0.889 | 0.657 | 0.599 | 0.174 | 0.098 | 0.161 | 0.001 |
| 1 zero-shot Dhee-IndicF5 | all | 45 | 0.546 | 0.562 | 0.953 | 0.939 | 0.716 | 0.734 | 0.224 | 0.170 | 0.562 | 0.515 |
| 2 zero-shot cascade + Dhee-IndicF5 | hi | 15 | 0.131 | 0.148 | 0.956 | 0.959 | 0.702 | 0.738 | 0.257 | 0.228 | 0.776 | 0.777 |
| 2 zero-shot cascade + Dhee-IndicF5 | ta | 15 | 0.118 | 0.126 | 0.957 | 0.962 | 0.726 | 0.769 | 0.333 | 0.281 | 0.999 | 0.999 |
| 2 zero-shot cascade + Dhee-IndicF5 | en | 15 | 0.375 | 0.760 | 0.954 | 0.950 | 0.702 | 0.694 | 0.213 | 0.183 | 0.114 | 0.001 |
| 2 zero-shot cascade + Dhee-IndicF5 | all | 45 | 0.208 | 0.345 | 0.955 | 0.957 | 0.710 | 0.734 | 0.268 | 0.231 | 0.630 | 0.593 |
| 4 Seed-VC trained (B-ws) + Dhee-IndicF5 | hi | 15 | 0.172 | 0.178 | 0.959 | 0.963 | 0.718 | 0.752 | 0.241 | 0.217 | 0.835 | 0.804 |
| 4 Seed-VC trained (B-ws) + Dhee-IndicF5 | ta | 15 | 0.152 | 0.128 | 0.959 | 0.963 | 0.728 | 0.763 | 0.316 | 0.280 | 0.999 | 0.999 |
| 4 Seed-VC trained (B-ws) + Dhee-IndicF5 | en | 15 | 0.329 | 0.767 | 0.952 | 0.949 | 0.710 | 0.729 | 0.246 | 0.215 | 0.140 | 0.000 |
| 4 Seed-VC trained (B-ws) + Dhee-IndicF5 | all | 45 | 0.218 | 0.357 | 0.956 | 0.958 | 0.719 | 0.748 | 0.268 | 0.237 | 0.658 | 0.601 |
| 4 Seed-VC trained (B-it) + Dhee-IndicF5 | hi | 15 | 0.190 | 0.145 | 0.952 | 0.955 | 0.708 | 0.736 | 0.226 | 0.211 | 0.843 | 0.829 |
| 4 Seed-VC trained (B-it) + Dhee-IndicF5 | ta | 15 | 0.124 | 0.134 | 0.963 | 0.963 | 0.731 | 0.770 | 0.303 | 0.272 | 0.998 | 0.999 |
| 4 Seed-VC trained (B-it) + Dhee-IndicF5 | en | 15 | 0.374 | 0.786 | 0.946 | 0.952 | 0.673 | 0.698 | 0.206 | 0.198 | 0.128 | 0.001 |
| 4 Seed-VC trained (B-it) + Dhee-IndicF5 | all | 45 | 0.229 | 0.355 | 0.954 | 0.957 | 0.704 | 0.735 | 0.245 | 0.227 | 0.657 | 0.610 |
| 6 zero-shot cascade, EZ-VC + Dhee-IndicF5 | hi | 15 | 0.152 | 0.153 | 0.957 | 0.959 | 0.678 | 0.721 | 0.213 | 0.193 | 0.805 | 0.767 |
| 6 zero-shot cascade, EZ-VC + Dhee-IndicF5 | ta | 15 | 0.153 | 0.091 | 0.963 | 0.962 | 0.717 | 0.744 | 0.327 | 0.283 | 0.942 | 0.952 |
| 6 zero-shot cascade, EZ-VC + Dhee-IndicF5 | en | 15 | 0.387 | 0.801 | 0.945 | 0.945 | 0.644 | 0.682 | 0.220 | 0.198 | 0.137 | 0.000 |
| 6 zero-shot cascade, EZ-VC + Dhee-IndicF5 | all | 45 | 0.231 | 0.348 | 0.955 | 0.955 | 0.679 | 0.716 | 0.254 | 0.224 | 0.628 | 0.573 |

### Per direction (CER / sim)

| system | cer hi→en | cer ta→en | cer en→en | cer hi→hi | cer ta→hi | cer en→hi | cer hi→ta | cer ta→ta | cer en→ta | sim hi→en | sim ta→en | sim en→en | sim hi→hi | sim ta→hi | sim en→hi | sim hi→ta | sim ta→ta | sim en→ta |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 zero-shot Dhee-IndicF5 | 0.717 | 0.797 | 0.012 | 0.203 | 0.256 | 1.21 | 0.158 | 0.087 | 1.478 | 0.947 | 0.891 | 0.97 | 0.951 | 0.945 | 0.968 | 0.962 | 0.96 | 0.979 |
| 2 zero-shot cascade + Dhee-IndicF5 | 0.445 | 0.667 | 0.012 | 0.092 | 0.131 | 0.171 | 0.07 | 0.064 | 0.219 | 0.94 | 0.953 | 0.968 | 0.951 | 0.96 | 0.959 | 0.955 | 0.952 | 0.962 |
| 4 Seed-VC trained (B-ws) + Dhee-IndicF5 | 0.407 | 0.549 | 0.03 | 0.11 | 0.189 | 0.215 | 0.085 | 0.099 | 0.273 | 0.947 | 0.945 | 0.963 | 0.953 | 0.961 | 0.962 | 0.957 | 0.953 | 0.967 |
| 4 Seed-VC trained (B-it) + Dhee-IndicF5 | 0.444 | 0.666 | 0.012 | 0.096 | 0.262 | 0.213 | 0.08 | 0.06 | 0.231 | 0.939 | 0.937 | 0.96 | 0.95 | 0.962 | 0.945 | 0.959 | 0.964 | 0.967 |
| 6 zero-shot cascade, EZ-VC + Dhee-IndicF5 | 0.51 | 0.599 | 0.051 | 0.124 | 0.116 | 0.215 | 0.042 | 0.069 | 0.349 | 0.938 | 0.927 | 0.971 | 0.961 | 0.958 | 0.953 | 0.961 | 0.96 | 0.967 |

### Highest-CER outputs (target text vs Whisper hypothesis)

_Per-clip examples (dataset sentences and ASR transcripts) removed from this copy._

## All v4 items (360: 40 per direction, 120 per target language)

_not run yet_

