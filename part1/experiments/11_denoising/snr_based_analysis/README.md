# SNR-based analysis: ASR with vs without DeepFilterNet2, on ordinary and on noisy clips

Two paired ablations on human-transcribed Vaani Bhojpuri clips. In each, the same 300 clips are transcribed twice —
with and without DeepFilterNet2 denoising — and everything else is identical: original audio, duration gate, peak
normalisation, indic-transcribe-core with 10 beams and the highest raw log-probability candidate, light WER/CER
against the same cleaned references. The two samples differ only in the clips' noise level, measured by WADA-SNR.

| | [`denoise_ablation_300/`](denoise_ablation_300/) | [`low_snr_denoise_300/`](low_snr_denoise_300/) |
|---|---|---|
| Clips | 300 random clips kept by language ID (seed 42) | 300 of the 908 clips a 20 dB WADA-SNR gate would reject (seed 42) |
| WER with / without denoising | 34.18 % / 34.16 % | 35.16 % / 34.27 % |
| CER with / without denoising | 12.57 % / 12.37 % | 13.14 % / 12.59 % |
| Denoising gain (WER points) | −0.02 | −0.89 (95 % paired bootstrap: −1.48 to −0.30) |
| Clips better / worse / tied with denoising | 40 / 47 / 213 | 32 / 59 / 209 |
| Effect on measured SNR | median +9.1 dB (higher on 267 of 300 clips) | audio changed on all 300 clips |

**Conclusion.** Denoising raises the measured SNR but not ASR accuracy: on ordinary clips it makes no difference, and
on the noisy clips — the ones it might have rescued — it makes the ASR worse. The low-SNR sample sits mostly just
below the gate (148 clips at 15–20 dB, 105 at 10–15 dB, 44 at 5–10 dB, 3 below 5 dB). This is why the final pipeline
neither denoises nor gates on SNR.

Files: `run.py` (the script, kept as a record; it ran on the cloud VM as `src_final.analysis.<name>.run`) and
`summary.json` (all aggregate numbers) in each folder; `low_snr_denoise_300/report.md` is the full write-up of the
noisy-clip comparison (its link to `../denoise_ablation_300/summary.json` resolves within this folder). The per-clip
tables and the sample manifests are not included (they contain transcripts).
