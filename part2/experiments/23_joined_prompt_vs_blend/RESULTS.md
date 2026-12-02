# 23 -- Results

## Cut joined prompt vs guidance blend, round-3 models at 25k (gold long sentences, normalised text; Whisper-large-v3)
From `../20_long_text_bridge/results/skip_compare_round3_models.md` (copied to `results/round3_25k_joined_vs_guidance.csv`).

| prompt | mean digit recall (6 runs, n=264 each) | mean all-digits-heard | mean CER digit set | mean CER long set (n=160 each) |
|---|---|---|---|---|
| guidance blend | 0.904 | 0.834 | 0.587 | 0.621 |
| cut joined prompt | 0.918 | 0.857 | 0.571 | 0.608 |

Per run, each version's paired difference to the frozen reference (v2 chunks) is n.s., e.g. c4 joined digit recall
+0.014 [-0.020, +0.048].

## Joined prompt + denoised enrollment vs the blend system (v4b, 720 items, round-2 weights)
Paired difference, candidate - blend system, 95 % bootstrap CI over items (`../28_*/results/final_jd/PER_PAIR.md`).
**better** / *worse* = CI excludes 0. Part 4 columns are the team's Part 4 evaluator (not included in Part 2's code).

| target | WavLM-SV | Whisper CER | main-ASR CER | UTMOSv2 (predicted MOS) | Part 4 naturalness | Part 4 pronunciation | Part 4 speaker sim |
|---|---|---|---|---|---|---|---|
| bho (n=360) | -0.005 *worse* | -0.000 | -0.000 | +0.055 **better** | - | - | - |
| en (n=120) | -0.005 *worse* | +0.010 *worse* | +0.010 *worse* | +0.062 | - | - | - |
| hi (n=120) | -0.006 *worse* | +0.003 | +0.001 | +0.051 | -0.244 *worse* | -0.009 | -0.887 *worse* |
| ta (n=120) | -0.008 *worse* | +0.005 | +0.005 | +0.088 **better** | -0.125 *worse* | +0.072 **better** | -0.800 *worse* |

The joined prompt was nevertheless chosen by listening; the measured speaker-similarity cost is reported as a limit.
