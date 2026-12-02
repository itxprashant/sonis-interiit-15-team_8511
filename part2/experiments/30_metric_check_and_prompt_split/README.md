# 30 -- Why the speaker and naturalness measures favour zero-shot; prompt split 10 s + 5 s (rejected)

**In the final pipeline: no** (analysis, and an ablation rejected by listening). Measured after folder 29, on the v4b
items; all automatic; "listening" = the team listened to the outputs, not a listening test. Paired differences with
a 95 % bootstrap CI over items.

## Question
After the prompt-text fix the final system beats the frozen zero-shot baseline on intelligibility, but zero-shot is
still ahead on speaker similarity (WavLM-SV -0.006 to -0.013, ECAPA -0.05 to -0.065, Part 4 CAM++ -0.68) and on the
Part 4 naturalness scorer e31_raw (-0.03 hi, -0.08 ta), while UTMOS22 (+0.19 hi, +0.22 ta) and listening prefer ours.
Zero-shot clones the ORIGINAL (noisy) enrollment; every speaker measure compares with that original.

## 1. Natural experiment: is it the converted donor half of the prompt? (720 items)
Voices whose prompt is the enrollment part alone (12 of 48) lose as much speaker similarity as voices with the joined
prompt (WavLM -0.008 vs -0.009, ECAPA -0.057 vs -0.054); per voice, the gap does not follow the donor part's share of
the prompt (Spearman -0.1). Not the donor. Per enrollee, the more the denoiser changed the enrollment, the larger the
WavLM gap against the original (Spearman +0.63) and the smaller against the denoised enrollment (-0.73).

## 2. Metric check: zero-shot's own outputs through our denoiser (same DeepFilterNet step, 720 items)
| measure | denoised zero-shot - zero-shot | final - zero-shot (for scale) |
|---|---|---|
| WavLM-SV vs original | -0.003 | -0.008 |
| ECAPA vs original | -0.014 | -0.055 |
| CAM++ (Part 4) hi / ta | -0.10 / -0.20 | -0.68 / -0.69 |
| e31_raw (Part 4) hi / ta | -0.047 / -0.128 | -0.032 / -0.085 |
| UTMOS22 (Part 4) hi / ta | +0.06 / +0.09 | +0.19 / +0.22 |

Removing only the noise costs zero-shot MORE e31_raw than our whole gap: the e31_raw gap is the scorer rewarding
recording noise (its real-speech anchors and training examples of "real" speech are raw phone / field recordings).
Denoising zero-shot's output costs it about a third of our WavLM gap, a quarter of our ECAPA gap and 15-30 % of the
CAM++ gap. Cleaning the REFERENCE instead (similarity to the denoised enrollment) halves the WavLM gap (-0.008 ->
-0.004) and shrinks ECAPA from -0.055 to -0.019. Either way a real speaker gap remains (sections 4 and 5).

## 3. Naturalness-scorer variants (does a variant still penalise the denoised zero-shot?)
| variant | denoised zero-shot - zero-shot, hi / ta | final - zero-shot, hi / ta |
|---|---|---|
| e31_raw (frozen) | -0.047 / -0.128 | -0.032 / -0.085 |
| Hindi anchor-distance weight 0 | -0.046 / -0.128 | -0.030 / -0.085 |
| e10b_anc0 (clean anchors) | -0.029 / -0.168 | -0.021 / -0.136 |
| 0.5 z(e31_raw) + 0.5 z(UTMOS22) | -0.11 / -0.15 | +0.09 / +0.09 (n.s.) |
| 0.25 z(e31_raw) + 0.75 z(UTMOS22) | +0.005 / +0.026 (n.s.) | +0.25 / +0.30 |

Only the 25 / 75 blend stops rewarding noise; the explicit anchor term (weight 0.1, Hindi only) is not where the
preference sits. The blend was NOT checked against Part 4's listener-labelled benchmark (not available here), so the
Part 4 scorer is unchanged.

## 4. Ablation: enrollee part <= 10 s + donor part <= 5 s (instead of 7.5 + 7.5 s), 360 hi / ta / en items
vs the current final: WavLM-SV +0.004, ECAPA +0.014 (hi +0.018, en +0.016, ta n.s.), Part 4 CAM++ gap to zero-shot
-0.68 -> -0.43 (hi), CER n.s. More of the real speaker in the prompt buys measured similarity. **Rejected by listening**
(2026-12-02): the 7.5 + 7.5 s prompt stays.

## 5. Noise-matched control: the final system vs the denoised zero-shot (paired, bootstrap 95 % CI)
| measure | final - zero-shot | final - denoised zero-shot |
|---|---|---|
| Whisper CER, all 720 / Tamil | -0.019 / -0.005 (n.s.) | -0.024 / -0.023 (better in every language) |
| WavLM-SV vs original / vs denoised enrollment | -0.008 / -0.004 | -0.006 / -0.004 (worse) |
| ECAPA vs original / vs denoised enrollment | -0.055 / -0.019 | -0.040 / -0.028 (worse) |
| CAM++ (Part 4) hi / ta | -0.68 / -0.69 | -0.58 / -0.49 (worse) |
| e31_raw (Part 4) hi / ta | -0.032 / -0.085 | +0.015 (n.s.) / +0.043 (better) |
| E52 (Part 4) hi / ta | -0.23 / -0.11 | -0.08 (worse) / +0.02 (n.s.) |
| UTMOS22 (Part 4) hi / ta | +0.19 / +0.22 | +0.14 / +0.13 (better) |
| UTMOSv2, all 720 | +0.04 | -0.07 (worse; Bhojpuri -0.11) |
| Part 4 pronunciation hi / ta (earlier scorer, see below) | +0.02 (n.s.) / +0.05 | +0.02 (n.s.) / +0.05 (better) |

The pronunciation row was scored with the Part 4 evaluator before its final pronunciation update; with the final one
(`results/part4/`, RESULTS.md section 3) the Hindi gap final - zero-shot is +0.013 [+0.001, +0.026] (significant). The
denoised zero-shot was not re-scored with it.

Against a zero-shot without its recording noise, ours stays better on intelligibility, UTMOS22, Tamil e31_raw and
Tamil pronunciation, and worse on speaker similarity, UTMOSv2 and Hindi E52. A zero-shot whose OUTPUT is denoised
would therefore beat ours on UTMOSv2; it was not considered as a system (it is not the declared baseline).

## 6. Speaker similarity by enrollment quality (12 enrollees split at the median SNR, 14.8 dB; fixed before looking)
Enrollment SNR = speech power / power removed by our DeepFilterNet step (2.1-31.4 dB over the 12 enrollees).
| gap final - zero-shot | all | clean (SNR > 14.8 dB) | noisy |
|---|---|---|---|
| WavLM-SV vs original (PS) | -0.008 | -0.005 [-0.007, -0.002] | -0.012 |
| ECAPA vs original | -0.055 | -0.040 [-0.047, -0.033] | -0.069 |
| ECAPA vs denoised enrollment | -0.019 | -0.019 | -0.018 |
| CAM++ (Part 4) | -0.69 | -0.45 [-0.57, -0.33] | -0.92 |
| Whisper CER | -0.019 | -0.020 | -0.017 |

Noisy enrollments double the speaker gap (Spearman SNR vs gap: WavLM +0.40, ECAPA +0.50); on clean enrollments it
halves but stays significant, and the gap against the denoised enrollment does not depend on SNR. Only 6 enrollees per
half (item CIs understate the speaker spread). The all-enrollee numbers stay the reported result.

## Conclusion
The naturalness gap to zero-shot on e31_raw is a measurement artefact (noise); part of the speaker gap is the same
artefact, the rest is a real trade-off of the prompt split, settled by listening in favour of the current prompt. In
PS points speaker similarity is a ratio to the real recordings capped at 1 (0.999 for both systems on the mid-term
set, 1.999 of 2 points each); naturalness is judged by listeners.
