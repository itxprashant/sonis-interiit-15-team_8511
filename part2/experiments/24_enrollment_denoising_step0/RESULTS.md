# 24 -- Results (`results/benchmark_report.md`; 1,200 items, 36 enrollees, CIs by enrollee)

| metric | original enrollment (control) | denoised enrollment | denoised - original, 95 % CI |
|---|---|---|---|
| WavLM-SV to the ORIGINAL enrollment (PS metric) | 0.9607 | 0.9579 | -0.0028 [-0.0049, -0.0008] sig. |
| ECAPA to the ORIGINAL enrollment | 0.7616 | 0.7403 | -0.0213 [-0.0287, -0.0140] sig. |
| WavLM-SV to the denoised enrollment | 0.9593 | 0.9611 | +0.0018 |
| ECAPA to the denoised enrollment | 0.7421 | 0.7522 | +0.0101 |
| CER (Whisper-large-v3, PS normalisation) | 0.1342 | 0.1301 | -0.0042 [-0.0144, +0.0035] n.s. |

By target language (WavLM-SV to the original): hi -0.0022 n.s. (n=240), ta -0.0020 n.s. (240), en -0.0054 sig. (240),
bho -0.0021 sig. (480). By gender: female -0.0006 n.s., male -0.0050 sig. Spearman over enrollees: SNR before vs
d_WavLM -0.14; SNR gain vs d_WavLM -0.25.

Enrollment self-similarity original vs denoised: ECAPA mean 0.962 (min 0.757), WavLM-SV 0.995; the more the denoiser
changed an enrollment, the lower its ECAPA self-similarity (Spearman -0.69), and those speakers lost the most similarity
in the pipeline (+0.56).

Step-0 reproduction on the cluster: 36 files, correlation min 1.0000, difference re signal max -89.9 dB.
