# 08 — Farthest-point (coverage) donor bank with quality and intelligibility filters

**Status: rejected** — failed its pre-registered pilot bar; the final bank (`bank/`) is the round-2 bank
(UTMOSv2 floor + k-medoids on centred ECAPA, 1,000 speakers per language).

## What was tried

Same cascade as round 2 (OmniVoice + trained Seed-VC B-ws + retrieved native donor, guidance blend 0.5); only the
BANK changes.

| Step | Choice |
|---|---|
| Candidates | the native-filtered pool the current bank was cut from: hi 3,192, ta 2,769, bho 2,353, en 767 |
| Filters | per language x gender: UTMOSv2 bottom 30 % dropped; main-ASR CER of the donor's native part vs its own transcript > 0.15 dropped (indic-transcribe-flex hi / ta, -core bho, Whisper-large-v3 en) |
| Selection | greedy farthest-point (k-center) to 500 per language x gender, starting from the most central speaker |
| Space | the Part 4 evaluator's own speaker embedders (WeSpeaker VoxCeleb CAM++ + speechbrain ECAPA), language-centred; similarity = mean of the two cosines; the same space for retrieval |
| Guard | the current ECAPA same-person thresholds (unchanged) |

Pre-registered pilot bar (set before running), new bank vs current bank, same system, v4b: Part 4 speaker-similarity
mean(hi, ta) >= +0.05, Part 4 pronunciation mean(hi, ta) >= -0.01, Bhojpuri WavLM-SV not lower, Bhojpuri Whisper CER
<= +0.005. Systems: untrained OmniVoice + trained Seed-VC (new bank vs current bank) and the bank-trained OmniVoice
(new bank vs current bank).

Code: `code/bank_fps.py` (stages `cer`, `emb`, `select`, `pool`; the `pool` stage also produced the filtered donor pool
of experiment 07). The donor picks and evaluation used the round-2 evaluation code.

## Outcome

**Failed the bar for both systems**: the Part 4 speaker-similarity gain over the current bank was +0.005 / +0.021
against the +0.05 bar, and Bhojpuri WavLM-SV was lower than with the current bank for the untrained system (-0.0025
[-0.0045, -0.0005]). Not adopted; the current bank stays.
