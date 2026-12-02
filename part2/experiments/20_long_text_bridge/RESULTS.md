# 20 -- Results (from `results/skip_compare_v1_v4.md`)

Gold sentences, Part 3-normalised text, Whisper-large-v3; system = the then-final blend-recipe system. Predicted measures.

| version | digit recall (digit set, n=264) | all digits heard | CER digit set | CER long set (n=160) |
|---|---|---|---|---|
| v1 one call | 0.904 | 0.792 | 0.588 | 0.623 |
| **v2 phrase chunks (final)** | **0.924** | 0.830 | 0.574 | 0.612 |
| v3 chunks + code floor | 0.890 | 0.807 | 0.597 | 0.653 |
| v4 chunks 6 s | 0.913 | 0.833 | 0.572 | 0.617 |
| v4 chunks 4 s | 0.911 | 0.841 | 0.580 | 0.612 |

Paired differences (PS Appendix A bootstrap, 95 % CI):

| comparison | digit recall | CER long set |
|---|---|---|
| v2 - v1 | +0.020 [-0.013, +0.052] | -0.011 [-0.032, +0.012] |
| v3 - v2 | -0.034 [-0.069, -0.003] | +0.041 [+0.018, +0.065] |
| 6 s - v2 | -0.012 [-0.041, +0.019] | +0.004 [-0.016, +0.025] |
| 4 s - v2 | -0.014 [-0.047, +0.020] | +0.000 [-0.018, +0.018] |

Pause halving (0.50 / 0.30 / 0.15 -> 0.25 / 0.15 / 0.075 s) was decided by listening; OmniVoice adds ~0.2 s of trailing
silence per chunk on top (removed later by the smooth join, folder 21).

Test sets (`results/testsets_report.md`, blend-recipe reference system, Part 3-normalised input, main-ASR =
indic-transcribe-flex hi/ta, indic-transcribe-core bho, Whisper en): gold hi main-ASR CER 0.337 / Whisper CER 0.444 /
digit recall 0.971 / WavLM-SV 0.976 (n=878); gold ta 0.336 / 0.456 / 0.998 / 0.978 (n=820). These are not results of the
final pipeline (which uses the joined prompt and the round-2 GOP-loss adapter); they are kept as the test of the bridge.
