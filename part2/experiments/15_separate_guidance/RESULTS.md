# Results — separate guidance

Predicted / automatic measures only; Part 4 evaluator scores are predicted. No listening test.

## Pilot A on dev24 (480 items; `results/A.md`)
sim4 / pron4 / nat4 = Part 4 speaker similarity / pronunciation / naturalness, mean of hi and ta; Bhojpuri = Whisper
CER and WavLM-SV. Differences vs the blend 0.5 of the same model. Means only (the bar is on means).

| model | setting (voice / donor) | d sim4 | d pron4 | d Bhojpuri CER | d Bhojpuri WavLM-SV | pass |
|---|---|---|---|---|---|---|
| untrained | 2 / 0 | -0.166 | -0.004 | +0.0062 | -0.0010 | no |
| untrained | 2 / 0.5 | +0.052 | -0.002 | +0.0090 | -0.0006 | no |
| untrained | 3 / 0.5 | +0.313 | -0.006 | +0.0306 | +0.0028 | no |
| untrained | 3 / 1 | +0.325 | -0.014 | +0.0604 | +0.0026 | no |
| trained | 2 / 0.5 | -0.193 | +0.013 | +0.0027 | +0.0001 | no |
| trained | 2 / 1 | +0.097 | +0.015 | -0.0008 | +0.0027 | no |
| trained | 3 / 0 | +0.284 | -0.002 | +0.0155 | +0.0019 | no |
| trained | 3 / 0.5 | +0.495 | +0.005 | +0.0135 | +0.0035 | no |
| trained | 3 / 1 | +0.568 | +0.001 | +0.0142 | +0.0046 | no |
| trained | 3 / 1, first half only | +0.441 | -0.004 | +0.0092 | +0.0022 | no |
| (zero-shot, vs trained blend) | — | +0.721 | -0.005 | +0.0549 | +0.0043 | — |

## v4b confirmation (720 items; `results/confirm_v4b.md`, `results/confirm_v4b.csv`; paired PS bootstrap)
| system | Part 4 naturalness (hi+ta) | Part 4 speaker sim. (hi+ta) | Part 4 pron. (hi+ta) | Bho WavLM-SV | Bho Whisper CER | Bho main-ASR CER | WavLM-SV (4 langs) | Whisper CER (4 langs) |
|---|---|---|---|---|---|---|---|---|
| zero-shot | 3.975 | 6.821 | 0.366 | 0.957 | 0.222 | 0.163 | 0.959 | 0.118 |
| A-nn, blend 0.5 | 3.994 | 6.050 | 0.401 | 0.955 | 0.198 | 0.136 | 0.952 | 0.109 |
| A-nn + blend-back 0.75 | 3.967 | 6.480 | 0.388 | 0.956 | 0.201 | 0.134 | 0.955 | 0.108 |
| A-nn + blend-back 0.75 + guidance | 3.992 | 6.886 | 0.371 | 0.958 | 0.210 | 0.139 | 0.957 | 0.113 |
| GOP model + blend-back 0.75 | 3.971 | 6.449 | 0.408 | 0.956 | 0.191 | 0.135 | 0.954 | 0.107 |
| **GOP model + blend-back 0.75 + guidance** (frozen candidate 2026-11-29) | 3.994 | 6.858 | 0.379 | 0.960 | 0.203 | 0.137 | 0.959 | 0.109 |

Guidance effect on the GOP model (with guidance minus without; n = 120 / 360):
| language | Part 4 naturalness | Part 4 speaker sim. | Part 4 pron. | WavLM-SV | Whisper CER |
|---|---|---|---|---|---|
| hi | +0.040 [+0.012, +0.065] | +0.386 [+0.282, +0.496] | -0.001 [-0.019, +0.016] | +0.003 [-0.000, +0.005] | -0.004 [-0.018, +0.011] |
| ta | +0.007 [-0.017, +0.033] | +0.433 [+0.306, +0.554] | -0.057 [-0.103, -0.011] | +0.006 [+0.003, +0.010] | +0.002 [-0.013, +0.015] |
| bho | — | — | — | +0.004 [+0.002, +0.006] | +0.011 [+0.005, +0.018] |
| en | — | — | — | +0.007 [+0.004, +0.010] | +0.001 [-0.000, +0.002] |

Frozen candidate vs zero-shot: Bhojpuri Whisper CER -0.019 [-0.027, -0.011], Bhojpuri main-ASR CER -0.026
[-0.031, -0.021], English Whisper CER -0.011 [-0.019, -0.005], English WavLM-SV -0.004 [-0.007, -0.001], Hindi Part 4
speaker similarity +0.192 [+0.086, +0.290]; other cells n.s.

The confirmation also includes a sibling "codebook-independent" adapter (trained without retrieved donors) with the same
inference settings; it was roughly equal to the codebook-trained ones after blend-back, and the GOP-loss model was kept
by the team's rule.
