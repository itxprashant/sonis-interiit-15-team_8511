# 12 — Round 2: Seed-VC continuation arms (B-ws vs B-it), and the cascade-level effect of Seed-VC training

## What was tried
Both round-1 Seed-VC fine-tunes were continued for 8,000 steps (<= 4.2 h; batch 16, LR 5e-5, from round-1
checkpoint 40000, weights + EMA, fresh optimizer) on round 1's conversion data plus the Bhojpuri clips at natural
share (`code/configs/`):
- **B-ws**: Seed-VC v1 with its released whisper-small content encoder;
- **B-it**: Seed-VC v1 with the indic-transcribe-flex encoder as content encoder (1024-d, new 1024 -> 512 input
  projection).
Each arm was trained twice: with the Part 1 pipeline Bhojpuri data (`_cbt`) and with the Part 1 baseline manifest
(`_vg`, for the voice-gain baseline). Rule fixed in advance (round 1's bar): the arm with lower CER, without lower
ECAPA / UTMOSv2, is used downstream for both data roots.

Converter test (`code/eval_seedvc.py`, set `dev`): 138 real clips of held-out speakers (bho 40, en 35, hi 33, ta 30),
each converted into ANOTHER held-out speaker of the same language (reference <= 20 s); Whisper-large-v3 CER (PS
normalisation, language forced), ECAPA / WavLM-SV cosine to the target speaker, ECAPA to the source speaker
(leakage), UTMOSv2 (predicted MOS).

## Outcome
B-ws chosen (team, 2026-11-28): lower CER than B-it and than base Seed-VC in every language; ECAPA
and UTMOSv2 not lower than base. B-it raised CER sharply (English 0.184 vs 0.041 for B-ws). Final Seed-VC = B-ws trained on the
pipeline data, EMA checkpoint 8000; the voice-gain baseline uses B-ws trained on the baseline data.

## In the final pipeline?
Yes for B-ws (`src/training/seedvc`, weights `seedvc/ema-8000.pth`); B-it no.

## Files
`code/` = the original code, copied with paths replaced by `${P2_WORK_DIR}` / `${P2_ROOT}` (it refers to the original project layout and does not run inside this repository).
