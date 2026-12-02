# 03 — Results (predicted metrics only; no human listening test; no metric measures emotion)

Full tables: `results/RESULTS_source.md` (per-clip examples removed). Per-system v4 summaries:
`results/v4_a_emo_summary_*.csv` (trained soft prompts) and `results/v4_base_summary_*.csv` (base OmniVoice), where the
suffix is the prompt set: `mix` (round-1 prompts), `mix_emo` (emotion prompts, base Seed-VC), `mix_emo_ws` (B-ws),
`mix_emo_it` (B-it).

## v4, all 360 items, paired trained - untrained on the same prompts (95 % bootstrap CI)

| comparison | n | ΔCER | ΔWavLM-SV | ΔECAPA | Δ ECAPA to donor |
|---|---|---|---|---|---|
| soft prompts trained − base, base Seed-VC | 360 | +0.001 [-0.007, +0.010] | +0.000 [-0.002, +0.003] | -0.024 [-0.032, -0.016] | -0.023 [-0.030, -0.016] |

Same direction with B-ws and B-it as converters (ECAPA -0.020 to -0.027 per language; see the source tables).

## Emotion showcase (28 Rasa acted sentences, means [95 % CI])

| system | n | CER | WavLM-SV | ECAPA |
|---|---|---|---|---|
| zero-shot OmniVoice (no cascade) | 28 | 0.077 [0.052, 0.112] | 0.960 [0.947, 0.970] | 0.756 [0.727, 0.784] |
| zero-shot cascade, emotion prompts | 28 | 0.087 [0.053, 0.134] | 0.961 [0.952, 0.969] | 0.725 [0.698, 0.750] |
| soft prompts trained, emotion prompts | 28 | 0.078 [0.052, 0.112] | 0.955 [0.948, 0.962] | 0.712 [0.686, 0.736] |
| both trained (B-ws) | 28 | 0.078 [0.048, 0.121] | 0.956 [0.948, 0.963] | 0.699 [0.670, 0.728] |

Paired on the showcase: trained − untrained cascade (base Seed-VC) CER -0.009 [-0.028, +0.006], ECAPA -0.013
[-0.034, +0.010]; emotion-prompt cascade − zero-shot: ECAPA -0.031 [-0.055, -0.006], donor leakage +0.035
[+0.015, +0.055]. Per-emotion cells have n = 4: indicative only.

Labeller check (text only, 300 Rasa sentences per language): 68 % Hindi, 54 % Tamil; it labels about half of
conversational targets as emotional; confidence thresholds did not help.
