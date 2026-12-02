# 28 -- Results (v4b, 720 items; predicted measures only, no listening test)

"final pipeline" below is the pipeline as fixed on 2026-12-01, with the round-3 c3 adapter; that adapter was later replaced by
the round-2 GOP-loss adapter (checkpoint 30000, experiment 18). `results/v4b_submitted/` evaluates the shipped system.

## Means (`results/means_v4b.csv`)
| system | target | n | WavLM-SV | ECAPA | Whisper CER | main-ASR CER | UTMOSv2 (predicted MOS) | Part 4 naturalness | Part 4 pronunciation | Part 4 speaker sim |
|---|---|---|---|---|---|---|---|---|---|---|
| final pipeline | bho | 360 | 0.9544 | 0.7157 | 0.2090 | 0.1475 | 2.595 | - | - | - |
| final pipeline | en | 120 | 0.9497 | 0.6971 | 0.0090 | 0.0090 | 2.725 | - | - | - |
| final pipeline | hi | 120 | 0.9532 | 0.7064 | 0.1018 | 0.0324 | 2.621 | 3.846 | 0.416 | 6.247 |
| final pipeline | ta | 120 | 0.9442 | 0.6686 | 0.1413 | 0.0648 | 2.615 | 3.758 | 0.344 | 5.985 |
| old weights + joined + denoise | bho | 360 | 0.9547 | 0.7146 | 0.2025 | 0.1364 | 2.674 | - | - | - |
| old weights + joined + denoise | en | 120 | 0.9540 | 0.7060 | 0.0124 | 0.0124 | 2.755 | - | - | - |
| old weights + joined + denoise | hi | 120 | 0.9537 | 0.7039 | 0.0990 | 0.0342 | 2.678 | 3.857 | 0.409 | 6.226 |
| old weights + joined + denoise | ta | 120 | 0.9477 | 0.6710 | 0.1411 | 0.0612 | 2.685 | 3.763 | 0.412 | 5.804 |
| previous final (blend) | bho | 360 | 0.9596 | 0.7662 | 0.2026 | 0.1366 | 2.619 | - | - | - |
| previous final (blend) | en | 120 | 0.9590 | 0.7666 | 0.0026 | 0.0026 | 2.694 | - | - | - |
| previous final (blend) | hi | 120 | 0.9600 | 0.7673 | 0.0956 | 0.0329 | 2.627 | 4.101 | 0.418 | 7.113 |
| previous final (blend) | ta | 120 | 0.9562 | 0.7412 | 0.1360 | 0.0562 | 2.597 | 3.887 | 0.339 | 6.604 |

Main-ASR = indic-transcribe-flex (hi, ta), indic-transcribe-core (bho), Whisper-large-v3 (en). Bhojpuri Whisper CER =
Whisper forced to Hindi against the all-Devanagari text.

## Paired: final pipeline - previous final (`results/final_jd3/PER_PAIR.md`; **better** / *worse* = 95 % CI excludes 0)
| target | WavLM-SV | Whisper CER | main-ASR CER | UTMOSv2 | Part 4 naturalness | Part 4 pronunciation | Part 4 speaker sim |
|---|---|---|---|---|---|---|---|
| bho (n=360) | -0.005 *worse* | +0.006 | +0.011 *worse* | -0.024 | - | - | - |
| en (n=120) | -0.009 *worse* | +0.006 *worse* | +0.006 *worse* | +0.031 | - | - | - |
| hi (n=120) | -0.007 *worse* | +0.006 | -0.001 | -0.006 | -0.255 *worse* | -0.002 | -0.866 *worse* |
| ta (n=120) | -0.012 *worse* | +0.005 | +0.009 *worse* | +0.018 | -0.130 *worse* | +0.004 | -0.618 *worse* |

No (enrollment language, target language) cell qualifies for either candidate (`PER_PAIR.md`, "Cells where a candidate
qualifies: none"). The old-weights run vs the previous final is in `results/final_jd/PER_PAIR.md` and folder 23.
