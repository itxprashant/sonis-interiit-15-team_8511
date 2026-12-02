# 07 — Results (v4b, 720 items; predicted metrics only; no human listening test)

Files: `results/means.csv` (per system x target language), `results/paired.csv` (paired differences, PS Appendix A
bootstrap procedure with seed 0, 95 % CI). Systems in the files: `S7_nn_nn` = bank-trained proposed model (round 2,
nearest bank donor, blend 0.5), `I1_indep_cur` = codebook-independent model + current bank, `I2_indep_fps` =
codebook-independent model + farthest-point bank. `p4_*` columns = scores of the team's Part 4 automatic evaluator
(naturalness, speaker similarity, pronunciation; Hindi and Tamil only; each on that evaluator's own scale), predicted, not human.

## Means (all 720 items)

| system | WavLM-SV | ECAPA | Whisper CER | main-ASR CER | UTMOSv2 (predicted MOS) |
|---|---|---|---|---|---|
| bank-trained (proposed, round 2) | 0.9526 | 0.7100 | 0.1386 | 0.0837 | 2.707 |
| codebook-independent + current bank | 0.9536 | 0.7182 | 0.1389 | 0.0856 | 2.710 |
| codebook-independent + farthest-point bank | 0.9541 | 0.7189 | 0.1444 | 0.0839 | 2.725 |

## Paired

Codebook-independent − bank-trained (same current bank):

| target | n | ΔWavLM-SV | ΔECAPA | ΔWhisper CER | Δmain-ASR CER | ΔP4 speaker sim |
|---|---|---|---|---|---|---|
| hi | 120 | +0.0016 [-0.0023, +0.0051] | +0.0211 [+0.0111, +0.0309] | +0.0045 [-0.0097, +0.0180] | +0.0004 [-0.0025, +0.0030] | +0.214 [+0.098, +0.332] |
| ta | 120 | +0.0012 [-0.0031, +0.0055] | +0.0045 [-0.0082, +0.0172] | -0.0100 [-0.0252, +0.0040] | +0.0021 [-0.0029, +0.0073] | +0.016 [-0.132, +0.154] |
| en | 120 | +0.0035 [+0.0012, +0.0059] | +0.0001 [-0.0067, +0.0073] | +0.0007 [0.0000, +0.0022] | +0.0007 [0.0000, +0.0022] | - |
| bho | 360 | +0.0000 [-0.0018, +0.0017] | +0.0077 [+0.0029, +0.0126] | +0.0022 [-0.0041, +0.0080] | +0.0027 [-0.0003, +0.0058] | - |
| all | 720 | +0.0011 [-0.0003, +0.0025] | +0.0082 [+0.0043, +0.0118] | +0.0003 [-0.0044, +0.0050] | +0.0019 [0.0000, +0.0038] | +0.115 [+0.022, +0.212] (hi+ta, 240) |

Farthest-point bank − current bank (codebook-independent model, no retraining), all 720 items: WavLM-SV +0.0004
[-0.0011, +0.0019], Whisper CER +0.0055 [-0.0008, +0.0114], main-ASR CER -0.0017 [-0.0036, +0.0003]; Hindi Part 4
speaker similarity -0.184 [-0.319, -0.047]; Tamil Part 4 pronunciation +0.043 [+0.002, +0.083]; Bhojpuri WavLM-SV
+0.0017 [+0.0002, +0.0035]. 25 cells x measures were tested, so one or two "significant" cells are expected by chance.
