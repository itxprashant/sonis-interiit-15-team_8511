# Raw-audio noise proxies versus ASR errors

This analysis covers all **10,763** clips retained by the amplitude, whole-clip
LID, and minimum-duration pipeline. The hypothesis is the **highest raw joint
log-probability candidate among ten ASR beams**. Light-normalized corpus WER/CER
are 32.00% / 11.59%. Features come from the **original audio before
amplification**; WER/CER use the selected transcript and its cleaned reference.
The reproducible extraction is in [`analyze.py`](analyze.py), with all results in
[`summary.json`](summary.json), [`metric_quintiles.csv`](metric_quintiles.csv),
and [`per_clip.csv`](per_clip.csv).

## What the metrics mean

- **WADA-SNR** infers a speech/noise ratio from the whole waveform's amplitude
  distribution. It is model-based and clips at 100 dB; no clean/noise tracks
  are measured.
- **VAD-SNR** is the energy ratio between loud and quiet frames under an energy
  activity heuristic. `usable_vad_snr_db` excludes digital-quiet clips and
  extreme activity ratios, but still is not a measured speech/noise separation.
- **Quiet-frame floor** is the 10th percentile of 25 ms frame levels. It can
  represent pauses, padding, quiet speech, or true background noise.
- **Spectral flatness** describes how noise-like the spectrum is; speech
  fricatives and recording response also affect it.
- RMS/peak level, crest factor, zero fraction, clipping ratio, and the active
  frame fraction are signal/recording descriptors, not direct noise measures.

## Measured relationship with errors

Spearman rho compares each raw metric with **per-clip light WER**. Values near
zero mean the metric barely orders clips by transcription difficulty. The
quintile columns are **corpus** WER; Q1 has the smallest metric values, Q5 the
largest. The test column reports correlation on the independent source test
split after thresholds were defined on train clips.

| Metric | Coverage | All-clip rho | Q1 WER | Q5 WER | Test rho |
|---|---:|---:|---:|---:|---:|
| WADA-SNR | 100% | +0.035 | 30.28% | 32.94% | +0.031 |
| Energy VAD-SNR | 100% | +0.032 | 30.48% | 32.81% | +0.020 |
| Valid-pause VAD-SNR | 91% | +0.022 | 30.55% | 31.98% | −0.000 |
| Spectral flatness | 100% | −0.007 | 32.08% | 32.06% | −0.046 |
| Quiet-frame floor | 100% | −0.045 | 33.71% | 30.85% | −0.044 |
| RMS level | 100% | −0.039 | 33.17% | 31.60% | −0.026 |
| Peak level | 100% | −0.051 | 33.34% | 32.08% | −0.042 |
| Zero fraction | 100% | +0.003 | 31.73% | 32.03% | −0.007 |

None is a strong predictor. The apparently higher error at *higher* WADA-SNR
is the opposite of what a calibrated acoustic SNR should show. WADA-SNR is
strongly associated with exact-zero sample fraction (rho **+0.694**) and
inversely associated with quiet-frame floor (rho **−0.788**). For the 934
clips at its **100 dB cap**, median exact-zero fraction is **4.9%** and median
quiet-frame floor is **−67.4 dBFS**. For the 5,455 clips below 20 dB WADA,
these medians are **0.09%** and **−35.4 dBFS**. This supports the interpretation
that pauses/digital zeros confound the whole-waveform estimate. It does not
prove that any individual clip is clean or noisy.

## Would a 20 dB WADA gate help?

| Population | Clips | Light WER | Light CER |
|---|---:|---:|---:|
| All retained clips | 10,763 | 32.00% | 11.59% |
| WADA <20 dB | 5,455 | 31.58% | 11.56% |
| WADA ≥20 dB | 5,308 | 32.41% | 11.63% |
| Test split, WADA <20 dB | 865 | 33.46% | 12.15% |
| Test split, WADA ≥20 dB | 944 | 32.67% | 11.68% |

The direction **reverses across splits**: keeping only WADA ≥20 dB worsens
full-population WER by about 0.41 points, while on test it lowers WER by about
0.37 points relative to all test clips but discards **48%** of them. The test
high-minus-low WER difference is −0.79 points with a clip bootstrap 95%
interval of roughly **[−2.51, +0.88] points**. This does not establish a
reliable gain. Filtering also changes the population being scored; it does
not improve transcripts for clips that are removed.

## Decision

Keep the current **no-SNR-gate** pipeline. No measured proxy supports an
automatic noise threshold for reducing errors while retaining coverage.
Raw peak/RMS level show weak, repeatable associations, but they indicate
recording level as much as noise, and amplification is already applied.

For a genuine accuracy intervention, test a proposed audio treatment on the
**same clips** against the same references, then stratify its paired WER/CER
change by a preregistered quality metric on test clips. The earlier 300-clip
low-WADA-SNR denoising ablation instead worsened WER by 0.89 points and CER by
0.55 points; it used a different preprocessing chain, so it is supporting
evidence rather than a matched ablation of this exact pipeline.

Quintiles of highly tied metrics such as clipping fraction and zero fraction
can split equal-valued clips arbitrarily; those group comparisons should not
be interpreted as usable thresholds. These observational correlations cannot
show how ASR would respond to controlled added noise.
