# 08 — Results (v4b, 720 items; a pilot, not a headline number; predicted metrics only; no human listening test)

Files: `results/means.csv`, `results/paired.csv` (paired, PS Appendix A bootstrap procedure, seed 0, 95 % CI),
`results/select.txt` (filter and selection counts). Systems in the files: `S3_svc_new` = untrained OmniVoice +
trained Seed-VC + current bank; `F3_svc_new_fps` = the same with the farthest-point bank; `S7_nn_nn` = bank-trained
OmniVoice + current bank; `F7_nn_fps` = the same with the farthest-point bank. `p4_*` = the team's Part 4 automatic
evaluator scores (Hindi and Tamil only; predicted, not human).

## Bank

After the filters (per language x gender): bho f 775 / m 771, en f 264 / m 232, hi f 1,070 / m 969, ta f 1,090 /
m 724 -> farthest-point kept 500 per cell (all for English): 3,496 speakers (bho 1,000, en 496, hi 1,000, ta 1,000).
Nearest-donor combined similarity of the 12 v4 enrollees, current vs new bank (mean): hi 0.479 vs 0.484, ta 0.447 vs
0.466, en 0.527 vs 0.527, bho 0.440 vs 0.424.

## Against the bar

| measure (new − current bank) | bar | untrained OmniVoice | bank-trained OmniVoice |
|---|---|---|---|
| Part 4 speaker similarity, hi + ta (n = 240) | >= +0.05 | +0.005 [-0.069, +0.080] **fail** | +0.021 [-0.079, +0.120] **fail** |
| Part 4 pronunciation, hi + ta (n = 240) | >= -0.01 | +0.001 [-0.027, +0.027] pass | -0.029 [-0.057, +0.001] **fail** |
| Bhojpuri WavLM-SV (n = 360) | not lower | -0.0025 [-0.0045, -0.0005] **fail** | -0.0004 [-0.0024, +0.0014] pass |
| Bhojpuri Whisper CER (n = 360) | <= +0.005 | +0.0041 [-0.0142, +0.0275] pass | +0.0119 [-0.0017, +0.0317] **fail** |

Other measures, all 720 items (untrained / trained): WavLM-SV -0.0008 [-0.0022, +0.0006] / -0.0005
[-0.0019, +0.0009]; main-ASR CER -0.0010 [-0.0035, +0.0016] / +0.0007 [-0.0011, +0.0026]; UTMOSv2 +0.001 / +0.008
(both n.s.); Part 4 naturalness hi + ta +0.029 [+0.008, +0.051] / -0.010 [-0.029, +0.008].
