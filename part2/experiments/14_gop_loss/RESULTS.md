# Results — GOP loss (A-gop) vs A-nn

Predicted / automatic measures; Part 4 evaluator scores are predicted. No listening test. Paired PS Appendix A bootstrap
(1,000 replicates, seed 0).

## Overall, v4b 720 items (`results/paired_gop_vs_nogop_eval_table.csv`)

Note: the `p4_speaker_similarity` and `p4_pronunciation` rows of that CSV are INVALID (do not use them: they disagree with the confirmation run, e.g. speaker similarity -6.3); the Part 4 comparison of the same two runs is `results/confirm_v4b_gop_rows.csv` (speaker similarity +0.090 hi / -0.163 ta; pronunciation +0.012 / +0.021, n.s.). The other rows are correct.
| measure | A-gop - A-nn [95 % CI] |
|---|---|
| WavLM-SV | -0.0008 [-0.0022, +0.0007] |
| ECAPA | +0.0023 [-0.0015, +0.0060] |
| Whisper CER | -0.0016 [-0.0081, +0.0067] |
| UTMOSv2 | +0.015 [-0.012, +0.040] |

## Per language (`results/confirm_v4b_gop_rows.csv`, candidate S9_gop_nn vs reference S7_nn_nn; n = 120 hi / ta / en, 360 bho)
| language | measure | A-gop | A-nn | difference [95 % CI] | verdict |
|---|---|---|---|---|---|
| hi | Part 4 naturalness | 4.073 | 4.089 | -0.016 [-0.038, +0.007] | n.s. |
| hi | Part 4 speaker similarity | 6.330 | 6.240 | +0.090 [-0.031, +0.203] | n.s. |
| hi | Part 4 pronunciation | 0.453 | 0.441 | +0.012 [-0.009, +0.035] | n.s. |
| hi | Whisper CER | 0.086 | 0.088 | -0.002 [-0.018, +0.011] | n.s. |
| ta | Part 4 speaker similarity | 5.698 | 5.861 | -0.163 [-0.335, -0.002] | worse |
| ta | Part 4 pronunciation | 0.382 | 0.361 | +0.021 [-0.021, +0.069] | n.s. |
| ta | Whisper CER | 0.143 | 0.148 | -0.005 [-0.018, +0.009] | n.s. |
| bho | WavLM-SV | 0.953 | 0.955 | -0.002 [-0.004, -0.000] | worse |
| bho | Whisper CER | 0.197 | 0.198 | -0.001 [-0.012, +0.014] | n.s. |
| bho | main-ASR CER | 0.132 | 0.136 | -0.004 [-0.007, -0.001] | better |
| en | WavLM-SV | 0.953 | 0.954 | -0.001 [-0.004, +0.003] | n.s. |

The same file also holds the GOP-loss model with adapter blend-back 0.75, with and without separate guidance, against
its references (see folders 15 and 16).

## Token recogniser (held-out speakers, greedy, PS-normalised CER; `results/recogniser_heldout_eval.txt`)
| language | clips | CER |
|---|---|---|
| bho | 1,174 | 0.2014 |
| en | 127 | 0.3971 |
| hi | 1,235 | 0.2367 |
| ta | 1,178 | 0.2744 |
The recogniser used by the GOP loss (shipped as `weights/gop_recognizer` in the large-files folder): AdamW lr 3e-4, no random-token noise,
51,247 steps, 75 min; CTC loss 4.02 (step 200) -> 0.53-0.71 (steps 50,200-51,200). A first run (lr 1e-3, 0-30 %
random-token noise, 30k steps) did not learn (held-out CER 1.00) and was not used.
