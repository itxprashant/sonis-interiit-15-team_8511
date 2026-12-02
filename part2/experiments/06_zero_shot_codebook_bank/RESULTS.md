# 06 — Results (v4, 360 items, base OmniVoice + base Seed-VC; predicted metrics only; no human listening test)

Files: `results/means.csv` (per system x target), `results/paired.csv` (paired differences, 95 % bootstrap CI),
`results/table.md` (means, 3 x 3 enrollment-by-target grids, by donor dataset), `results/eer.csv` +
`results/choice.json` (embedding choice), `results/RESULTS_source.md` / `SUMMARY_source.md` (the experiment's own
reports, unchanged apart from the title).

## Embedding choice (EER, 300 bank speakers per language, 20 different-speaker trials each)

| model | centred | EER hi | EER ta | EER en | mean |
|---|---|---|---|---|---|
| ECAPA | yes | 4.7 % | 4.3 % | 1.4 % | **3.4 %** |
| ECAPA | no | 5.7 % | 5.0 % | 1.4 % | 4.0 % |
| CAM++ | yes | 7.7 % | 5.3 % | 1.7 % | 4.9 % |
| WavLM-SV | no | 13.0 % | 13.0 % | 6.4 % | 10.8 % |

WavLM-SV (the PS metric) identifies the right speaker top-1 only 27-43 % of the time; retrieval therefore does not
optimise the PS metric directly.

## Headline paired differences

| comparison | targets | n | ΔWavLM-SV | ΔECAPA | ΔCER | ΔMMS-LID P(target) |
|---|---|---|---|---|---|---|
| nearest − random bank donor | hi + ta | 240 | +0.0044 [+0.0018, +0.0071] | +0.0050 [-0.0019, +0.0124] | +0.0015 [-0.016, +0.018] | +0.024 [-0.009, +0.058] |
| nearest − IndicTTS donor | hi + ta | 240 | +0.0065 [+0.0035, +0.0093] | - | +0.030 [+0.014, +0.047] | - |
| random bank − IndicTTS donor | all | 360 | +0.0016 [-0.0006, +0.0038] | -0.0022 [-0.0078, +0.0033] | +0.0199 [+0.0088, +0.0310] | -0.0276 [-0.0506, -0.0042] |
| nearest − random bank donor | all | 360 | +0.0029 [+0.0008, +0.0050] | +0.0026 [-0.0033, +0.0087] | -0.0005 [-0.0122, +0.0119] | +0.0174 [-0.0058, +0.0411] |

English targets: no change. Random donors' Tamil CER by donor dataset: IndicVoices 0.206, IndicVoices-R 0.133
(IndicTTS 0.145): donor recording quality matters. Best of top-5 after conversion: ECAPA +0.0099 over random (all
items; partly selection, since the rerank uses ECAPA), WavLM-SV no better than nearest, MMS-LID lower (hi + ta -0.038
vs IndicTTS). Leakage: ECAPA to the donor doubles (0.49 vs 0.23) because the donor is chosen to resemble the enrollee;
the excess over the enrollee's own similarity to that donor is negative (-0.07).
