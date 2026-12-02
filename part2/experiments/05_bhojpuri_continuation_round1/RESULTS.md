# 05 — Results (v4b, 720 items; predicted metrics only; no human listening test)

Files: `results/v4b_means.csv` (round-1 system and its Bhojpuri continuation, per target language),
`results/v4b_paired_continuation_vs_round1.csv` (paired, continuation − round 1, PS Appendix A bootstrap, seed 0).

| target | n | system | WavLM-SV | Whisper CER | main-ASR CER | Vaani-LID P(bho) | UTMOSv2 (predicted MOS) |
|---|---|---|---|---|---|---|---|
| bho | 360 | round 1 (A-full 40k + B-it) | 0.9595 | 0.2004 | 0.1453 | 0.4735 | 2.650 |
| bho | 360 | + Bhojpuri continuation | 0.9589 | 0.2005 | 0.1448 | 0.4407 | 2.638 |
| all | 720 | round 1 | 0.9578 | 0.1435 | 0.0889 | - | 2.642 |
| all | 720 | + Bhojpuri continuation | 0.9567 | 0.1429 | 0.0885 | - | 2.641 |

Paired (continuation − round 1), Bhojpuri items, n = 360: WavLM-SV -0.0006 [-0.0023, +0.0011]; Whisper CER +0.0001
[-0.0071, +0.0081]; main-ASR CER -0.0005 [-0.0042, +0.0033]; Vaani-LID P(bho) -0.0328 [-0.0571, -0.0093];
UTMOSv2 -0.012 [-0.055, +0.031]. English WavLM-SV -0.0037 [-0.0067, -0.0011]; nothing else significant.

Bhojpuri CER here: Whisper forced to Hindi against the all-Devanagari transcript; main ASR = indic-transcribe-core
(`bho`, 10 beams, best raw log-probability).

Comparison with the round-2 proposed system (from the round-2 evaluation, same items): round 2 − this continuation,
Bhojpuri: main-ASR CER -0.0084 [-0.0125, -0.0049], Vaani-LID P(bho) +0.2036 [+0.1755, +0.2325], WavLM-SV -0.0042
[-0.0062, -0.0026]; all 720 items: UTMOSv2 +0.066 [+0.036, +0.095], ECAPA -0.029 [-0.035, -0.023].
