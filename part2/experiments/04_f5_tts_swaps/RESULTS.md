# 04 — Results (v4 listening subset, 45 items; predicted metrics only; no human listening test)

Full tables per model (per target language, per direction, vs OmniVoice on the same items):
`results/RESULTS_indicf5.md`, `results/RESULTS_dhee_indicf5.md`, `results/RESULTS_spring_f5.md` (per-clip examples
removed) and `results/summary_*.csv`. Means over all 45 items [95 % bootstrap CI where given].

| TTS | system | CER | WavLM-SV | ECAPA | OmniVoice CER, same items |
|---|---|---|---|---|---|
| IndicF5 | zero-shot | 0.562 [0.438, 0.679] | 0.939 [0.914, 0.960] | 0.734 | 0.071 |
| IndicF5 | cascade, base Seed-VC | 0.345 [0.255, 0.437] | 0.957 [0.951, 0.963] | 0.734 | 0.059 |
| IndicF5 | cascade, B-ws | 0.357 [0.269, 0.451] | 0.958 [0.949, 0.967] | 0.748 | 0.064 |
| IndicF5 | cascade, EZ-VC | 0.348 [0.255, 0.443] | 0.955 [0.949, 0.961] | 0.716 | 0.085 |
| Dhee-IndicF5 | zero-shot | 0.546 [0.393, 0.709] | 0.953 [0.940, 0.962] | 0.716 | 0.071 |
| Dhee-IndicF5 | cascade, base Seed-VC | 0.208 [0.149, 0.271] | 0.955 [0.949, 0.962] | 0.710 | 0.059 |
| Dhee-IndicF5 | cascade, B-ws | 0.218 [0.165, 0.277] | 0.956 [0.949, 0.963] | 0.719 | 0.064 |
| SPRING_F5 | zero-shot | 0.078 [0.056, 0.106] | 0.960 [0.953, 0.966] | 0.764 | 0.071 |
| SPRING_F5 | cascade, base Seed-VC | 0.067 [0.046, 0.093] | 0.958 [0.952, 0.964] | 0.724 | 0.059 |
| SPRING_F5 | cascade, B-ws | 0.058 [0.040, 0.082] | 0.956 [0.949, 0.962] | 0.729 | 0.064 |
| SPRING_F5 | cascade, B-it | 0.084 [0.052, 0.122] | 0.956 [0.950, 0.961] | 0.717 | 0.054 |
| SPRING_F5 | cascade, EZ-VC | 0.089 [0.058, 0.124] | 0.958 [0.953, 0.963] | 0.723 | 0.085 |

Per target language (IndicF5): English CER 0.76-0.84 for every system (English is outside its languages); Hindi
cascade 0.145-0.178, Tamil 0.091-0.134 vs OmniVoice 0.105-0.143 / 0.050-0.099. Zero-shot IndicF5 breaks with an
English enrollment (en->hi CER 0.93, en->ta 1.02).

The OmniVoice prompts are the full pvc_mix (17.5-29 s) while the F5 prompts are cut to 7.5 s per part, so both the TTS
and the prompt length differ in the "OmniVoice, same items" column.
