# 01 — Results (predicted metrics only; no human listening test)

Source: per-item v3 scores computed on the original VM (aggregated here: `results/v3_cascade_candidates_summary.csv`).
Hindi + Tamil targets of the v3 set. `natzs`, `vc_natzs`, `vc_zs` were scored for ECAPA only (no Whisper / WavLM
scores for them exist in the record). Means, no CIs in the source.

| system | slice | n | CER | WavLM-SV | ECAPA to enrollment | ECAPA to native donor |
|---|---|---|---|---|---|---|
| zeroshot | all hi/ta targets | 120 | 0.0495 | 0.9710 | 0.7985 | 0.3130 |
| natzs | all hi/ta targets | 120 | - | - | 0.2678 | 0.8357 |
| vc_natzs | all hi/ta targets | 120 | - | - | 0.7528 | 0.2982 |
| vc_zs | all hi/ta targets | 120 | - | - | 0.7972 | 0.2523 |
| pvc_nat | all hi/ta targets | 120 | 0.0518 | 0.9545 | 0.7027 | 0.3617 |
| pvc_mix | all hi/ta targets | 120 | 0.0556 | 0.9645 | 0.7649 | 0.3486 |
| zeroshot | English enrollment only (PS-valid) | 60 | 0.0466 | 0.9696 | 0.7954 | 0.2932 |
| pvc_nat | English enrollment only | 60 | 0.0481 | 0.9577 | 0.7007 | 0.3401 |
| pvc_mix | English enrollment only | 60 | 0.0550 | 0.9642 | 0.7696 | 0.3329 |

(full table incl. `natzs` / `vc_*` on the English-enrollment slice: `results/v3_cascade_candidates_summary.csv`)

Reading:
- Stage 1 alone (`natzs`) sounds like the donor (ECAPA to enrollment 0.27); conversion recovers most of the voice
  (`vc_natzs` 0.75) but stays below zero-shot (0.80). Conversion of the zero-shot output itself costs nothing
  (`vc_zs` 0.797).
- Putting the enrollment in the prompt (`pvc_mix`) keeps more voice than converted native clips alone (`pvc_nat`):
  ECAPA 0.765 vs 0.703, WavLM-SV 0.9645 vs 0.9545.
- No system beat zero-shot on CER on these (easy, read-style) targets; the cascade's purpose (native pronunciation)
  is not measured by CER or speaker similarity. Only 60 items are PS-valid (English enrollment); Gujarati and Bengali
  enrollments are outside the PS.
- Voice-bank pilot (one enrollee, 10 Hindi sentences, from the project log): every IndicVoices-R donor beat the
  IndicTTS artist on output ECAPA (0.758-0.778 vs 0.753) except the farthest (0.722); the nearest donor equalled the
  median-ranked one (0.778); the nearest had lower MMS-LID P(hi) (0.81 vs 0.94). n = 10: indicative only.
- Language-contrastive guidance: no scored run in the record.
