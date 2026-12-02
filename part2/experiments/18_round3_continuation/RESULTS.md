# Results — round 3 (v4b 720 items, under the then-final inference recipe)

Predicted / automatic measures only; Part 4 evaluator scores are predicted. No listening test is reported here.
Reference = round-2 final (GOP model, blend-back 0.75, separate guidance). Full reports: `results/REPORT.md` (means +
paired CIs per language and the gold long sentences), `results/PER_PAIR.md` (per target language and per enrollment ->
target pair; `per_target.csv`, `per_pair.csv`), interim 25k reports `results/REPORT_interim_25k_*.md`.
REPORT.md uses PS Appendix A bootstrap (seed 0, key `<language>:<measure>`); PER_PAIR.md uses a plain percentile
bootstrap (2,000 resamples, seed 0).

## Means (Part 4 = mean of hi and ta; WavLM-SV / Whisper CER / UTMOSv2 = mean over the 4 languages)
| system | Part 4 natural. | Part 4 speaker sim. | Part 4 pron. | UTMOSv2 | WavLM-SV | Whisper CER | Bho Whisper CER |
|---|---|---|---|---|---|---|---|
| **round-2 final (reference; the shipped adapter)** | 3.994 | 6.858 | 0.379 | 2.634 | 0.959 | 0.109 | 0.203 |
| c1 conv 55k | 3.994 | 6.877 | 0.374 | 2.625 | 0.960 | 0.129 | 0.215 |
| c2 conv + long 50k | 3.979 | 6.908 | 0.382 | 2.612 | 0.959 | 0.113 | 0.204 |
| c3 strong conv + long 50k (briefly the final adapter; not shipped: the round-2 final was kept after listening) | 3.988 | 6.824 | 0.391 | 2.602 | 0.959 | 0.110 | 0.205 |
| c4 original mix + long 55k | 4.005 | 6.851 | 0.391 | 2.605 | 0.959 | 0.112 | 0.199 |
| c5 conv + long from base 50k | 3.973 | 6.826 | 0.378 | 2.654 | 0.959 | 0.113 | 0.203 |
| c6 conv + long, no GOP 55k | 3.981 | 6.874 | 0.382 | 2.620 | 0.960 | 0.116 | 0.214 |

## Significant paired differences vs the reference (95 % CI excludes 0; all other cells n.s.)
| run | better | worse |
|---|---|---|
| c1 55k | — | ta Whisper CER +0.065 [+0.001, +0.185]; bho Whisper CER +0.012; bho main-ASR CER +0.004; hi UTMOSv2 -0.072 |
| c2 50k | ta Part 4 speaker sim. +0.101 [+0.008, +0.189] | bho main-ASR CER +0.004 [+0.001, +0.007]; hi UTMOSv2 -0.067 |
| c3 50k | — | — |
| c4 55k | — | bho main-ASR CER +0.003 [+0.000, +0.006] |
| c5 50k | en UTMOSv2 +0.082 [+0.018, +0.153] | bho main-ASR CER +0.006 [+0.002, +0.009] |
| c6 55k | en WavLM-SV +0.003 [+0.001, +0.006] | bho Whisper CER +0.012; bho main-ASR CER +0.006; hi UTMOSv2 -0.074 |

## Gold long sentences (normalised text, chunked inference; 264 digit-set / 160 long-set items)
| version | digit recall | all digits heard | Whisper CER, long set |
|---|---|---|---|
| reference | 0.915 | 0.830 | 0.613 |
| c3 50k | 0.922 | 0.841 | 0.621 |
c3 50k minus reference: digit recall +0.007 [-0.017, +0.033], long-set CER +0.007 [-0.013, +0.029] (n.s.). Whisper writes
spoken digits as numerals, which inflates CER on these number-heavy texts; digit recall is the fairer measure.
The report also lists 25k checkpoints with a joined prompt (`_J`); none differs significantly from the reference.
