# 11_denoising — does denoising the audio help the ASR?

**Short answer: no.** DeepFilterNet2 does remove noise (shown by a positive control), but on real Vaani Bhojpuri
clips it did not lower the ASR word error rate, and on noisy clips it raised it. The final pipeline therefore applies
**no denoising and no SNR gate**: `src/pre_asr/audio.py` only peak-normalises the amplitude.

| Experiment | Folder | Clips | Result |
|---|---|---|---|
| Positive control: does the denoiser remove noise? | [`dnsmos_positive_control/`](dnsmos_positive_control/) | 10 clips with deliberately added noise (white, pink, brown, blue, 50 Hz hum, crackle, rain, traffic, babble, siren + wind) | DNSMOS P.835 background-noise score (BAK) rises from 0.97–3.53 to 4.05–4.21 (mean +2.08); overall quality (OVRL) +1.11; speech quality (SIG) +0.15. **The denoiser works as a denoiser.** |
| ASR with vs without denoising, ordinary clips | [`snr_based_analysis/denoise_ablation_300/`](snr_based_analysis/denoise_ablation_300/) | 300 random clips kept by language ID (seed 42) | WER 34.18 % with denoising vs 34.16 % without; CER 12.57 % vs 12.37 %. Per clip: 40 better, 47 worse, 213 tied. **No benefit**, although the measured SNR rose (median +9.1 dB). |
| ASR with vs without denoising, noisy clips | [`snr_based_analysis/low_snr_denoise_300/`](snr_based_analysis/low_snr_denoise_300/) | 300 of the 908 clips rejected by a 20 dB WADA-SNR gate (seed 42) | WER 35.16 % with denoising vs 34.27 % without (+0.89 points worse); CER 13.14 % vs 12.59 %. Per clip: 32 better, 59 worse, 209 tied. 95 % paired-bootstrap interval of the denoising gain: −1.48 to −0.30 WER points. **Denoising hurt.** |

Both ASR comparisons use the same original audio, the same model (indic-transcribe-core, 10 beams, highest raw
log-probability candidate) and the same scoring (light WER/CER); only the denoising step differs. Details and the
noise-level breakdown are in [`snr_based_analysis/README.md`](snr_based_analysis/README.md).

## What is and is not included

- Code, notes and aggregate results only, as in the other experiment folders. The scripts are kept **as a record**:
  they ran from their original locations (`denoising_trial/` on a local machine; the `src_final.analysis` package on
  the cloud VM) and import code that is not part of this repository, so they do not run from here.
- Not included: the audio (the 10 noisy and 10 denoised trial WAVs, the Vaani clips), the per-clip result tables and
  the 300-clip sample manifests (they contain Vaani transcripts and ASR hypotheses), and the DNSMOS ONNX model (its
  source and SHA-256 are in [`dnsmos_positive_control/README.md`](dnsmos_positive_control/README.md)).
- `snr_based_analysis/low_snr_denoise_300/report.md` and `summary.json` are identical to the copies in
  `../10_midterm_analyses/low_snr_denoise_300/`; here they sit next to the code that produced them and the high-SNR
  comparison.
- In `dnsmos_positive_control/denoised_deepfilternet2/preprocess_config.json` the absolute input/output paths of the
  local machine were shortened to repository-relative paths (`denoising_trial/…`); nothing else in the copied files
  was changed. The copied `README.md` of that folder ends before its "Vaani 100-clip correlation check" section,
  whose files are not included.
