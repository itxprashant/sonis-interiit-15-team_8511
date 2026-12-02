# Results — adapter blend-back

Predicted / automatic measures only; Part 4 evaluator scores are predicted. No listening test.

## Pilot B, dev24 (480 items; `results/B.md`), A-nn model, blend 0.5 inference, differences vs beta 1
| beta | Part 4 speaker sim. (hi+ta) | d | Part 4 pron. | d | Part 4 natural. | Bhojpuri Whisper CER | d | Bhojpuri WavLM-SV | pass |
|---|---|---|---|---|---|---|---|---|---|
| 1 (reference) | 5.746 | — | 0.362 | — | 4.016 | 0.182 | — | 0.959 | |
| **0.75** | 6.137 | +0.391 | 0.372 | +0.010 | 3.990 | 0.184 | +0.002 | 0.960 | **PASS** |
| 0.5 | 6.198 | +0.452 | 0.373 | +0.011 | 3.980 | 0.192 | +0.010 | 0.962 | no |
| 0.25 | 6.205 | +0.459 | 0.364 | +0.001 | 3.979 | 0.202 | +0.020 | 0.962 | no |
| 0 (base) | 6.225 | +0.479 | 0.374 | +0.012 | 3.971 | 0.201 | +0.018 | 0.963 | no |
Means; bar on means (speaker-similarity gain >= +0.24, naturalness >= -0.03).

## v4b confirmation, beta 0.75 vs 1, A-nn model (paired PS bootstrap; `results/confirm_v4b_blendback_rows.csv`)
| language | Part 4 naturalness | Part 4 speaker sim. | Part 4 pron. | WavLM-SV | Whisper CER |
|---|---|---|---|---|---|
| hi (120) | -0.022 [-0.052, +0.006] | +0.464 [+0.283, +0.638] | -0.032 [-0.067, +0.001] | +0.005 [+0.001, +0.008] | -0.005 [-0.018, +0.007] |
| ta (120) | -0.031 [-0.056, -0.008] | +0.397 [+0.254, +0.535] | +0.007 [-0.038, +0.055] | +0.006 [+0.002, +0.010] | -0.002 [-0.017, +0.013] |
| bho (360) | — | — | — | +0.001 [-0.000, +0.003] | +0.003 [-0.005, +0.012] (main-ASR -0.002 [-0.005, +0.001]) |
| en (120) | — | — | — | +0.001 [-0.002, +0.004] | +0.000 [+0.000, +0.001] |

GOP-loss model, beta 0.75 vs 1: Part 4 speaker similarity hi +0.397 [+0.217, +0.595], ta +0.472 [+0.326, +0.645];
WavLM-SV hi +0.003, ta +0.005, bho +0.003 (all CIs above 0); Hindi Whisper CER +0.013 [+0.001, +0.026] and Hindi
Part 4 pronunciation -0.034 [-0.067, -0.006] worse; Tamil naturalness -0.033 [-0.058, -0.008].

## Round 3: beta 1.0 vs 0.75 (v4b 720 items; means from `../18_round3_continuation/results/REPORT.md`)
| checkpoint | beta | Part 4 natural. (hi+ta) | Part 4 speaker sim. (hi+ta) | Part 4 pron. | UTMOSv2 | WavLM-SV (4 langs) | Whisper CER | Bho Whisper CER |
|---|---|---|---|---|---|---|---|---|
| c1 conversational 55k | 0.75 | 3.994 | 6.877 | 0.374 | 2.625 | 0.960 | 0.129 | 0.215 |
| c1 conversational 55k | 1.0 | 3.978 | 6.492 | 0.379 | 2.615 | 0.957 | 0.116 | 0.220 |
| c4 original mix + long 55k | 0.75 | 4.005 | 6.851 | 0.391 | 2.605 | 0.959 | 0.112 | 0.199 |
| c4 original mix + long 55k | 1.0 | 4.009 | 6.454 | 0.389 | 2.635 | 0.957 | 0.110 | 0.197 |
| c6 conv + long, no GOP 55k | 0.75 | 3.981 | 6.874 | 0.382 | 2.620 | 0.960 | 0.116 | 0.214 |
| c6 conv + long, no GOP 55k | 1.0 | 3.975 | 6.628 | 0.399 | 2.632 | 0.958 | 0.118 | 0.217 |
All systems with separate guidance (the round-3 inference recipe). Paired CIs of the beta-1.0 systems against the
round-2 reference (GOP model, beta 0.75, guidance) are in `results/round3_blendback1_vs_final.csv` (e.g. c4 55k beta
1.0: Part 4 speaker similarity hi -0.347 [-0.520, -0.173], ta -0.463 [-0.640, -0.287]; WavLM-SV hi -0.006
[-0.010, -0.002]). There is no paired test of 1.0 vs 0.75 on the same checkpoint.
