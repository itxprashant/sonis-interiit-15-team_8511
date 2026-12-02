# Cascade with IndicF5 instead of OmniVoice (eval set v4) — results

TTS checkpoint: IndicF5 (ai4bharat/IndicF5, models/indicf5), its default settings (32 NFE steps, CFG 2, sway -1, speed 1), seeds as every OmniVoice system.

Nothing trained. Systems numbered as in the OmniVoice cascade table (1, 2, 4, 6). Metrics as in eval_omni.py:
CER = whisper-large-v3 (language forced, PS normalisation NFC → lowercase → strip punctuation → collapse whitespace); sim = WavLM-base-plus-sv cosine to the enrollment (the PS speaker metric); ecapa = spkrec-ecapa-voxceleb cosine to the enrollment; sim_nat / ecapa_nat = cosine to the native reference voice of the target language and gender (leakage of the native voice into the output, lower is better); lid_tgt / lid_src = MMS-LID-4017 posterior of the target / enrollment language; dur = output seconds. All objective; no human listening test was run. Means; [95 % bootstrap CI] where n >= 20.

**English targets are outside IndicF5's 11 supported languages** — their numbers measure it out of scope.

Per-clip tables are not included in this copy; `summary_*.csv` beside this file are the aggregates.

## Reference prompts (each part cut to <= 7.5 s; cut text = Whisper words)

- 2 zero-shot cascade + IndicF5: 36 prompts, 13.2-15.0 s (median 14.5); enrollment part cut in 36, native part cut in 6
- 4 Seed-VC trained (B-ws) + IndicF5: 36 prompts, 13.2-15.0 s (median 14.5); enrollment part cut in 36, native part cut in 6
- 4 Seed-VC trained (B-it) + IndicF5: 36 prompts, 13.2-15.0 s (median 14.5); enrollment part cut in 36, native part cut in 6
- 6 zero-shot cascade, EZ-VC + IndicF5: 36 prompts, 12.7-15.3 s (median 14.4); enrollment part cut in 36, native part cut in 15
- 1 zero-shot IndicF5: the whole enrollment clip (10.3-18.4 s), dataset transcript, not clipped

## Listening subset (45 items: 5 per direction, 15 per target language)

### Per system x target language

| system | tgt | n | cer | sim | ecapa | sim_nat | ecapa_nat | lid_tgt | lid_src | dur |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 zero-shot IndicF5 | en | 15 | 0.836 | 0.889 | 0.599 | 0.799 | 0.098 | 0.001 | 0.014 | 3.366 |
| 1 zero-shot IndicF5 | hi | 15 | 0.440 | 0.964 | 0.790 | 0.873 | 0.181 | 0.757 | 0.272 | 10.483 |
| 1 zero-shot IndicF5 | ta | 15 | 0.409 | 0.965 | 0.813 | 0.890 | 0.232 | 0.788 | 0.333 | 14.511 |
| 2 zero-shot cascade + IndicF5 | en | 15 | 0.760 | 0.950 | 0.694 | 0.882 | 0.183 | 0.001 | 0.015 | 3.841 |
| 2 zero-shot cascade + IndicF5 | hi | 15 | 0.148 | 0.959 | 0.738 | 0.881 | 0.228 | 0.777 | 0.263 | 8.301 |
| 2 zero-shot cascade + IndicF5 | ta | 15 | 0.126 | 0.962 | 0.769 | 0.907 | 0.281 | 0.999 | 0.333 | 12.180 |
| 4 Seed-VC trained (B-ws) + IndicF5 | en | 15 | 0.767 | 0.949 | 0.729 | 0.882 | 0.215 | 0.000 | 0.050 | 3.839 |
| 4 Seed-VC trained (B-ws) + IndicF5 | hi | 15 | 0.178 | 0.963 | 0.752 | 0.885 | 0.217 | 0.804 | 0.263 | 8.295 |
| 4 Seed-VC trained (B-ws) + IndicF5 | ta | 15 | 0.128 | 0.963 | 0.763 | 0.910 | 0.280 | 0.999 | 0.333 | 12.052 |
| 4 Seed-VC trained (B-it) + IndicF5 | en | 15 | 0.786 | 0.952 | 0.698 | 0.882 | 0.198 | 0.001 | 0.035 | 3.838 |
| 4 Seed-VC trained (B-it) + IndicF5 | hi | 15 | 0.145 | 0.955 | 0.736 | 0.877 | 0.211 | 0.829 | 0.264 | 8.280 |
| 4 Seed-VC trained (B-it) + IndicF5 | ta | 15 | 0.134 | 0.963 | 0.770 | 0.909 | 0.272 | 0.999 | 0.333 | 11.696 |
| 6 zero-shot cascade, EZ-VC + IndicF5 | en | 15 | 0.801 | 0.945 | 0.682 | 0.866 | 0.198 | 0.000 | 0.057 | 3.924 |
| 6 zero-shot cascade, EZ-VC + IndicF5 | hi | 15 | 0.153 | 0.959 | 0.721 | 0.877 | 0.193 | 0.767 | 0.236 | 8.316 |
| 6 zero-shot cascade, EZ-VC + IndicF5 | ta | 15 | 0.091 | 0.962 | 0.744 | 0.910 | 0.283 | 0.952 | 0.331 | 12.323 |

### Per system, all targets

| system | n | cer | sim | ecapa | sim_nat | ecapa_nat | lid_tgt | lid_src | dur |
|---|---|---|---|---|---|---|---|---|---|
| 1 zero-shot IndicF5 | 45 | 0.562 [0.438, 0.679] | 0.939 [0.914, 0.960] | 0.734 | 0.854 | 0.170 | 0.515 | 0.206 | 9.454 |
| 2 zero-shot cascade + IndicF5 | 45 | 0.345 [0.255, 0.437] | 0.957 [0.951, 0.963] | 0.734 | 0.890 | 0.231 | 0.593 | 0.204 | 8.107 |
| 4 Seed-VC trained (B-ws) + IndicF5 | 45 | 0.357 [0.269, 0.451] | 0.958 [0.949, 0.967] | 0.748 | 0.892 | 0.237 | 0.601 | 0.215 | 8.062 |
| 4 Seed-VC trained (B-it) + IndicF5 | 45 | 0.355 [0.262, 0.452] | 0.957 [0.951, 0.962] | 0.735 | 0.889 | 0.227 | 0.610 | 0.211 | 7.938 |
| 6 zero-shot cascade, EZ-VC + IndicF5 | 45 | 0.348 [0.255, 0.443] | 0.955 [0.949, 0.961] | 0.716 | 0.884 | 0.224 | 0.573 | 0.208 | 8.188 |

### IndicF5 vs OmniVoice on the same items (same sentences, seeds, conversions)

OmniVoice prompts are the full 17.5-29 s pvc_mix; IndicF5 prompts are the 7.5 s-per-part cuts, so the TTS AND the prompt length differ. n = 5 per direction: indicative only.

| system | tgt | n | cer IndicF5 | cer OmniVoice | sim IndicF5 | sim OmniVoice | ecapa IndicF5 | ecapa OmniVoice | ecapa_nat IndicF5 | ecapa_nat OmniVoice | lid_tgt IndicF5 | lid_tgt OmniVoice |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 zero-shot IndicF5 | hi | 15 | 0.440 | 0.133 | 0.964 | 0.963 | 0.790 | 0.756 | 0.181 | 0.184 | 0.757 | 0.807 |
| 1 zero-shot IndicF5 | ta | 15 | 0.409 | 0.076 | 0.965 | 0.969 | 0.813 | 0.789 | 0.232 | 0.256 | 0.788 | 0.987 |
| 1 zero-shot IndicF5 | en | 15 | 0.836 | 0.005 | 0.889 | 0.960 | 0.599 | 0.779 | 0.098 | 0.191 | 0.001 | 0.219 |
| 1 zero-shot IndicF5 | all | 45 | 0.562 | 0.071 | 0.939 | 0.964 | 0.734 | 0.775 | 0.170 | 0.210 | 0.515 | 0.671 |
| 2 zero-shot cascade + IndicF5 | hi | 15 | 0.148 | 0.122 | 0.959 | 0.962 | 0.738 | 0.747 | 0.228 | 0.240 | 0.777 | 0.794 |
| 2 zero-shot cascade + IndicF5 | ta | 15 | 0.126 | 0.050 | 0.962 | 0.959 | 0.769 | 0.761 | 0.281 | 0.301 | 0.999 | 0.999 |
| 2 zero-shot cascade + IndicF5 | en | 15 | 0.760 | 0.005 | 0.950 | 0.959 | 0.694 | 0.783 | 0.183 | 0.223 | 0.001 | 0.226 |
| 2 zero-shot cascade + IndicF5 | all | 45 | 0.345 | 0.059 | 0.957 | 0.960 | 0.734 | 0.764 | 0.231 | 0.255 | 0.593 | 0.673 |
| 4 Seed-VC trained (B-ws) + IndicF5 | hi | 15 | 0.178 | 0.133 | 0.963 | 0.963 | 0.752 | 0.731 | 0.217 | 0.217 | 0.804 | 0.839 |
| 4 Seed-VC trained (B-ws) + IndicF5 | ta | 15 | 0.128 | 0.053 | 0.963 | 0.961 | 0.763 | 0.770 | 0.280 | 0.309 | 0.999 | 1.000 |
| 4 Seed-VC trained (B-ws) + IndicF5 | en | 15 | 0.767 | 0.006 | 0.949 | 0.958 | 0.729 | 0.784 | 0.215 | 0.224 | 0.000 | 0.218 |
| 4 Seed-VC trained (B-ws) + IndicF5 | all | 45 | 0.357 | 0.064 | 0.958 | 0.961 | 0.748 | 0.762 | 0.237 | 0.250 | 0.601 | 0.685 |
| 4 Seed-VC trained (B-it) + IndicF5 | hi | 15 | 0.145 | 0.105 | 0.955 | 0.962 | 0.736 | 0.735 | 0.211 | 0.215 | 0.829 | 0.710 |
| 4 Seed-VC trained (B-it) + IndicF5 | ta | 15 | 0.134 | 0.054 | 0.963 | 0.965 | 0.770 | 0.755 | 0.272 | 0.292 | 0.999 | 0.999 |
| 4 Seed-VC trained (B-it) + IndicF5 | en | 15 | 0.786 | 0.004 | 0.952 | 0.954 | 0.698 | 0.746 | 0.198 | 0.205 | 0.001 | 0.134 |
| 4 Seed-VC trained (B-it) + IndicF5 | all | 45 | 0.355 | 0.054 | 0.957 | 0.961 | 0.735 | 0.745 | 0.227 | 0.237 | 0.610 | 0.615 |
| 6 zero-shot cascade, EZ-VC + IndicF5 | hi | 15 | 0.153 | 0.143 | 0.959 | 0.960 | 0.721 | 0.731 | 0.193 | 0.223 | 0.767 | 0.833 |
| 6 zero-shot cascade, EZ-VC + IndicF5 | ta | 15 | 0.091 | 0.099 | 0.962 | 0.965 | 0.744 | 0.729 | 0.283 | 0.290 | 0.952 | 0.999 |
| 6 zero-shot cascade, EZ-VC + IndicF5 | en | 15 | 0.801 | 0.014 | 0.945 | 0.958 | 0.682 | 0.734 | 0.198 | 0.231 | 0.000 | 0.193 |
| 6 zero-shot cascade, EZ-VC + IndicF5 | all | 45 | 0.348 | 0.085 | 0.955 | 0.961 | 0.716 | 0.731 | 0.224 | 0.248 | 0.573 | 0.675 |

### Per direction (CER / sim)

| system | cer hi→en | cer ta→en | cer en→en | cer hi→hi | cer ta→hi | cer en→hi | cer hi→ta | cer ta→ta | cer en→ta | sim hi→en | sim ta→en | sim en→en | sim hi→hi | sim ta→hi | sim en→hi | sim hi→ta | sim ta→ta | sim en→ta |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 zero-shot IndicF5 | 0.801 | 0.915 | 0.793 | 0.151 | 0.238 | 0.932 | 0.109 | 0.098 | 1.02 | 0.955 | 0.754 | 0.959 | 0.969 | 0.958 | 0.965 | 0.971 | 0.969 | 0.956 |
| 2 zero-shot cascade + IndicF5 | 0.8 | 0.767 | 0.711 | 0.088 | 0.153 | 0.203 | 0.082 | 0.057 | 0.239 | 0.939 | 0.941 | 0.97 | 0.957 | 0.961 | 0.959 | 0.957 | 0.963 | 0.965 |
| 4 Seed-VC trained (B-ws) + IndicF5 | 0.789 | 0.812 | 0.699 | 0.084 | 0.256 | 0.193 | 0.094 | 0.057 | 0.234 | 0.958 | 0.921 | 0.969 | 0.962 | 0.961 | 0.966 | 0.958 | 0.962 | 0.969 |
| 4 Seed-VC trained (B-it) + IndicF5 | 0.774 | 0.804 | 0.781 | 0.098 | 0.147 | 0.191 | 0.132 | 0.068 | 0.201 | 0.936 | 0.962 | 0.959 | 0.952 | 0.955 | 0.957 | 0.961 | 0.963 | 0.964 |
| 6 zero-shot cascade, EZ-VC + IndicF5 | 0.812 | 0.775 | 0.816 | 0.11 | 0.118 | 0.232 | 0.04 | 0.068 | 0.164 | 0.943 | 0.931 | 0.96 | 0.961 | 0.963 | 0.952 | 0.969 | 0.955 | 0.961 |

### Highest-CER outputs (target text vs Whisper hypothesis)

_Per-clip examples (dataset sentences and ASR transcripts) removed from this copy._

## All v4 items (360: 40 per direction, 120 per target language)

_not run yet_

