# DNSMOS P.835 noise trial

The 10 WAV files in this directory are scored before and after the earlier
DeepFilterNet2 run. `score_dnsmos.py` uses Microsoft's unpersonalized DNSMOS
P.835 model to predict speech quality (`SIG`), background-noise quality (`BAK`),
and overall quality (`OVRL`). Higher scores are better; low `BAK` suggests
intrusive background noise. These are predicted listening scores, not SNR dB.

Run from the repository root:

```bash
.venv/bin/python -B denoising_trial/score_dnsmos.py
```

Output: `denoising_trial/dnsmos_scores.csv`. The script scores the raw WAVs in
`denoising_trial/` and matches them by filename to
`denoising_trial/denoised_deepfilternet2/`. All scores are computed locally.

Model source: Microsoft's
[`DNSMOS/DNSMOS/sig_bak_ovr.onnx`](https://github.com/microsoft/DNS-Challenge/tree/master/DNSMOS/DNSMOS)
from the DNS-Challenge repository. The saved model SHA-256 is
`269fbebdb513aa23cddfbb593542ecc540284a91849ac50516870e1ac78f6edd`.
The scoring windows and calibration match its
[`dnsmos_local.py`](https://github.com/microsoft/DNS-Challenge/blob/master/DNSMOS/dnsmos_local.py).
The separate P.808 model is not used.

The ten filenames describe deliberately added noise. This is a positive-control
trial, not a calibration set for a Bhojpuri production gate. A cutoff requires
labelled noisy and clean Bhojpuri clips and a held-out ASR/coverage check.

