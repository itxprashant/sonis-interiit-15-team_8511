# Pilot B: adapter blend-back (dev24)

training loss to recover (untrained minus trained sim4, same inference): +0.479; bar = half of it

| system | sim4 | pron4 | nat4 | Bhojpuri CER | Bhojpuri WavLM-SV | dsim4 | dpron4 | dbcer | dbsim | pass |
|---|---|---|---|---|---|---|---|---|---|---|
| P_t_blend (beta 1, reference) | 5.746 | 0.362 | 4.016 | 0.182 | 0.959 | +0.000 | +0.000 | +0.0000 | +0.0000 |  |
| P_B_beta075 | 6.137 | 0.372 | 3.990 | 0.184 | 0.960 | +0.391 | +0.010 | +0.0020 | +0.0007 | PASS |
| P_B_beta050 | 6.198 | 0.373 | 3.980 | 0.192 | 0.962 | +0.452 | +0.011 | +0.0098 | +0.0026 | - |
| P_B_beta025 | 6.205 | 0.364 | 3.979 | 0.202 | 0.962 | +0.459 | +0.001 | +0.0198 | +0.0033 | - |
| P_B_beta000 | 6.225 | 0.374 | 3.971 | 0.201 | 0.963 | +0.479 | +0.012 | +0.0181 | +0.0037 | - |

per target language, Part 4 speaker similarity (hi, ta) / Bhojpuri WavLM-SV + Whisper CER:

- P_t_blend: bho: P4 sim nan WavLM 0.959 CER 0.182; en: P4 sim nan WavLM 0.962 CER 0.011; hi: P4 sim 5.914 WavLM 0.961 CER 0.043; ta: P4 sim 5.578 WavLM 0.957 CER 0.152
- P_B_beta075: bho: P4 sim nan WavLM 0.960 CER 0.184; en: P4 sim nan WavLM 0.964 CER 0.012; hi: P4 sim 6.195 WavLM 0.962 CER 0.036; ta: P4 sim 6.079 WavLM 0.963 CER 0.165
- P_B_beta050: bho: P4 sim nan WavLM 0.962 CER 0.192; en: P4 sim nan WavLM 0.963 CER 0.018; hi: P4 sim 6.261 WavLM 0.962 CER 0.037; ta: P4 sim 6.135 WavLM 0.962 CER 0.165
- P_B_beta025: bho: P4 sim nan WavLM 0.962 CER 0.202; en: P4 sim nan WavLM 0.966 CER 0.018; hi: P4 sim 6.282 WavLM 0.961 CER 0.042; ta: P4 sim 6.128 WavLM 0.965 CER 0.241
- P_B_beta000: bho: P4 sim nan WavLM 0.963 CER 0.201; en: P4 sim nan WavLM 0.964 CER 0.016; hi: P4 sim 6.277 WavLM 0.961 CER 0.038; ta: P4 sim 6.172 WavLM 0.965 CER 0.160

winner: P_B_beta075
