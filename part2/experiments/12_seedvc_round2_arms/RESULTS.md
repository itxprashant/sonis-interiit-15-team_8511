# Results — Seed-VC round-2 arms (converter alone, 138 dev conversions)

Source: `results/summary_dev_conversion.csv` (one row per arm x language). CER = Whisper-large-v3 (PS normalisation;
Bhojpuri transcribed as Hindi). Means over conversions; no CIs were computed for this test. Predicted metrics only.

| arm | CER bho (40) | CER en (35) | CER hi (33) | CER ta (30) | ECAPA bho | ECAPA en | ECAPA hi | ECAPA ta | UTMOSv2 bho | UTMOSv2 hi |
|---|---|---|---|---|---|---|---|---|---|---|
| base Seed-VC | 0.310 | 0.045 | 0.226 | 0.369 | 0.785 | 0.753 | 0.641 | 0.675 | 2.46 | 2.36 |
| **B-ws (pipeline data)** | **0.269** | **0.041** | **0.223** | **0.352** | 0.787 | 0.766 | 0.657 | 0.721 | 2.58 | 2.43 |
| B-it (pipeline data) | 0.324 | 0.184 | 0.326 | 0.497 | 0.785 | 0.751 | 0.663 | 0.714 | 2.65 | 2.39 |
| B-ws (baseline data) | 0.268 | 0.053 | 0.198 | 0.325 | 0.783 | 0.773 | 0.658 | 0.717 | 2.58 | 2.56 |
| B-it (baseline data) | 0.393 | 0.241 | 0.307 | 0.521 | 0.779 | 0.740 | 0.668 | 0.708 | 2.64 | 2.44 |

WavLM-SV to the target speaker: base 0.960 / 0.960 / 0.907 / 0.912 (bho / en / hi / ta), B-ws 0.959 / 0.963 / 0.911 /
0.927, B-it 0.962 / 0.962 / 0.914 / 0.933.

## Inside the cascade (v4b, 720 items, paired PS bootstrap; from `10_codebook_trained_cascade_arms/results/paired.csv`)
Untrained OmniVoice + B-ws (S3) minus untrained OmniVoice + base Seed-VC (S2b), both nearest donor and blend 0.5:
WavLM-SV -0.0016 [-0.0028, -0.0003], ECAPA -0.0028 [-0.0062, +0.0010], Whisper CER -0.0002 [-0.0067, +0.0075],
main-ASR CER -0.0003 [-0.0033, +0.0026], UTMOSv2 +0.037 [+0.009, +0.063].
