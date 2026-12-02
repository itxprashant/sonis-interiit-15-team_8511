# Does denoising help clips rejected by the 20 dB SNR gate?

The earlier 2,000-clip run skipped SNR but **kept DeepFilterNet2 enabled**, so all 908 clips that the later full run rejected for `snr_wada_in<20.0` were already denoised and transcribed with ten beams. This experiment samples 300 of those 908 clips with `random.Random(42)` and reruns only the comparison arm **without denoising**. Both arms use the same original audio, duration gate, peak normalization, high-pass filter, edge trim, IndicTranscribe Core model, ten beams, and maximum raw-log-probability candidate selection. SNR is skipped in both arms so these clips can reach ASR.

| On the same 300 low-SNR clips | With denoising | Without denoising |
|---|---:|---:|
| Light corpus WER | **35.16%** | **34.27%** |
| Light corpus CER | **13.14%** | **12.59%** |

Denoising produced **47 more word errors** and **127 more character errors** on this sample, or **0.89 WER points** and **0.55 CER points** worse. At clip level, denoising helped 32, no denoising helped 59, and 209 tied on word-error count. The output audio SHA-256 differed on all 300 clips, confirming that the denoising path materially changed the signal.

A paired clip bootstrap (3,000 resamples, seed 42) gives a 95% interval for the *denoising gain* of **−1.48 to −0.30 WER points** and **−0.91 to −0.22 CER points**. This is evidence of harm in this randomly selected low-SNR sample. It does not establish a causal effect for every one of the 908 eligible clips or for other model/denoiser settings.

Most sampled clips were close to the gate: 148 had 15–<20 dB, 105 had 10–<15 dB, 44 had 5–<10 dB, and three had <5 dB. The earlier [high-SNR 300-clip ablation](../denoise_ablation_300/summary.json) showed essentially no WER benefit from denoising. Together, these checks argue against assuming that denoising rescues SNR-rejected clips for this ASR model.

Reproduce on the VM with [`run.py`](run.py). Derived files: [`summary.json`](summary.json), [`per_clip.csv`](per_clip.csv), and the exact [`sample_raw_manifest.csv`](sample_raw_manifest.csv).
