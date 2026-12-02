# Results — round-2 codebook-trained cascade (v4b, 720 items)

All measures are predicted / automatic: WavLM-SV cosine to the enrollment and Whisper-large-v3 CER (PS tools; Bhojpuri
transcribed as Hindi against the all-Devanagari text), main-ASR CER (indic-transcribe-flex hi/ta, indic-transcribe-core
bho, Whisper en), ECAPA cosine, UTMOSv2 (predicted MOS), and Part 4 evaluator scores (predicted; Part 4's own models).
No human listening test. CIs: paired, PS Appendix A bootstrap (1,000 replicates, positions 24 / 974, seed 0; keys
`<comparison>/<metric>/<language>`). n = 720 for "all", 120 per hi / ta / en target, 360 Bhojpuri.

## Paired comparisons, all 720 items (A minus B) — from `results/paired.csv`
| comparison | WavLM-SV | ECAPA | Whisper CER | main-ASR CER | UTMOSv2 |
|---|---|---|---|---|---|
| **bar**: S7 (A-nn) vs S5 (A-rand), nearest donor | +0.0002 [-0.0012, +0.0016] | -0.0028 [-0.0066, +0.0007] | -0.0011 [-0.0057, +0.0033] | +0.0008 [-0.0007, +0.0024] | +0.015 [-0.013, +0.039] |
| retrieval at inference: S7 vs S6 | +0.0017 [+0.0002, +0.0034] | +0.0007 [-0.0041, +0.0055] | +0.0010 [-0.0039, +0.0063] | -0.0009 [-0.0027, +0.0007] | +0.005 [-0.024, +0.033] |
| retrieval train + inference: S7 vs S4 | +0.0007 [-0.0009, +0.0023] | +0.0007 [-0.0042, +0.0056] | -0.0035 [-0.0089, +0.0021] | -0.0001 [-0.0020, +0.0017] | +0.007 [-0.021, +0.037] |
| OmniVoice training: S7 vs S3 | -0.0031 [-0.0045, -0.0017] | -0.0311 [-0.0363, -0.0263] | -0.0028 [-0.0107, +0.0042] | -0.0050 [-0.0077, -0.0022] | +0.040 [+0.011, +0.067] |
| bank vs IndicTTS donor (untrained): S2 vs S1 | +0.0027 [+0.0010, +0.0042] | +0.0004 [-0.0036, +0.0044] | -0.0021 [-0.0088, +0.0053] | +0.0009 [-0.0032, +0.0055] | -0.011 [-0.041, +0.017] |
| proposed vs zero-shot: S7 vs S0 | -0.0055 [-0.0071, -0.0038] | -0.0464 [-0.0518, -0.0416] | -0.0141 [-0.0203, -0.0081] | -0.0161 [-0.0198, -0.0128] | +0.080 [+0.048, +0.110] |
| proposed vs untrained cascade: S7 vs S1 | -0.0016 [-0.0032, +0.0000] | -0.0332 [-0.0382, -0.0283] | -0.0259 [-0.0329, -0.0193] | -0.0174 [-0.0215, -0.0138] | +0.112 [+0.080, +0.143] |
| proposed vs earlier Bhojpuri continuation: S7 vs S8 | -0.0041 [-0.0056, -0.0027] | -0.0287 [-0.0347, -0.0232] | -0.0043 [-0.0099, +0.0013] | -0.0048 [-0.0074, -0.0024] | +0.066 [+0.036, +0.095] |
| Bhojpuri continuation: S8 vs S10 | -0.0010 [-0.0024, +0.0003] | -0.0011 [-0.0060, +0.0034] | -0.0007 [-0.0062, +0.0047] | -0.0004 [-0.0028, +0.0022] | -0.001 [-0.032, +0.027] |

Reading: training lowers CER and raises predicted MOS but moves the voice away from the enrollee (ECAPA -0.03 to
-0.05, WavLM-SV -0.003 to -0.006 vs the untrained systems); retrieval of the donor during training adds nothing
measurable. The voice loss motivated the adapter blend-back pilot (`16_adapter_blend_back/`).

## Per-language means (selection from `results/summary_now.md`; full table there and in `results/means.csv`)
| system | Part 4 speaker sim. (hi+ta, predicted) | Part 4 pronunciation (hi+ta, predicted) | bho WavLM-SV | bho Whisper CER | bho main-ASR CER | en WavLM-SV | en Whisper CER |
|---|---|---|---|---|---|---|---|
| S0 zero-shot | 6.821 | 0.366 | 0.957 | 0.222 | 0.163 | 0.963 | 0.014 |
| S1 untrained cascade | 6.807 | 0.366 | 0.956 | 0.250 | 0.169 | 0.956 | 0.010 |
| S3 untrained OmniVoice + new Seed-VC | 6.528 | 0.360 | 0.958 | 0.203 | 0.147 | 0.957 | 0.003 |
| S5 A-rand, nearest donor | 6.043 | 0.387 | 0.954 | 0.201 | 0.136 | 0.954 | 0.001 |
| S7 A-nn, nearest donor | 6.050 | 0.401 | 0.955 | 0.198 | 0.136 | 0.954 | 0.001 |
| S10 round-1 trained cascade | 6.451 | 0.375 | 0.959 | 0.200 | 0.145 | 0.962 | 0.003 |

Note: in `summary_now.*` the S9 row's Part 4 speaker-similarity / pronunciation values (-0.279 / 0.500) are
placeholders written before its Part 4 scores existed; the correct S9 values are in `14_gop_loss/RESULTS.md`.

## Related controls (sibling studies; quoted from `results/analysis_paired_trained_2026-11-29.md`)
- An OmniVoice adapter trained WITHOUT retrieved donors ("codebook-independent"), with the current bank at inference,
  vs S7: WavLM-SV en +0.004 [+0.001, +0.006], Part 4 speaker similarity hi +0.214 [+0.086, +0.351], other measures n.s.
  except UTMOSv2 hi -0.074 [-0.140, -0.003].
- Farthest-point bank selection instead of k-medoids (same codebook-independent model): Part 4 speaker similarity hi
  -0.184 [-0.319, -0.042], pronunciation ta +0.043 [+0.000, +0.087], others n.s. -> k-medoids bank kept.
