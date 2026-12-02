# Denoised-enrollment benchmark (whole pipeline, final system)

Items scored in both arms: 1200 of 1,200 (36 enrollees)
Arm clean = enrollment denoised with DeepFilterNet 3 (full suppression) BEFORE the whole pipeline (donor retrieval, Seed-VC, final OmniVoice + bridge); arm noisy = original enrollment. Same sentence and seed in both arms.

## Absolute means

| metric | noisy arm | clean arm |
|---|---|---|
| WavLM-SV to the ORIGINAL enrollment (PS metric) | 0.9607 | 0.9579 |
| ECAPA to the ORIGINAL enrollment | 0.7616 | 0.7403 |
| WavLM-SV to the denoised enrollment | 0.9593 | 0.9611 |
| ECAPA to the denoised enrollment | 0.7421 | 0.7522 |
| CER (Whisper-large-v3, PS normalisation) | 0.1342 | 0.1301 |

## Paired differences, clean - noisy (positive = denoising helped; for CER negative = helped)

### WavLM-SV to the original enrollment

| subset | items | enrollees | clean - noisy | 95% CI (by enrollee) | | enrollees with diff > 0 |
|---|---|---|---|---|---|---|
| all items | 1200 | 36 | -0.0028 | [-0.0049, -0.0008] | sig. | 39% |
| target hi | 240 | 36 | -0.0022 | [-0.0050, +0.0007] | n.s. | 42% |
| target ta | 240 | 36 | -0.0020 | [-0.0042, +0.0003] | n.s. | 31% |
| target en | 240 | 36 | -0.0054 | [-0.0088, -0.0023] | sig. | 39% |
| target bho | 480 | 36 | -0.0021 | [-0.0044, -0.0001] | sig. | 44% |
| enrollment language hi | 400 | 12 | -0.0035 | [-0.0084, +0.0005] | n.s. | 50% |
| enrollment language ta | 400 | 12 | -0.0031 | [-0.0069, +0.0010] | n.s. | 33% |
| enrollment language en | 400 | 12 | -0.0017 | [-0.0033, +0.0002] | n.s. | 33% |
| female | 600 | 18 | -0.0006 | [-0.0039, +0.0022] | n.s. | 61% |
| male | 600 | 18 | -0.0050 | [-0.0078, -0.0027] | sig. | 17% |
| same donor in both arms | 735 | 34 | -0.0029 | [-0.0049, -0.0010] | sig. | 35% |
| different donor | 465 | 27 | -0.0026 | [-0.0057, +0.0005] | n.s. | 41% |
| noisiest half of enrollees | 640 | 18 | -0.0023 | [-0.0055, +0.0004] | n.s. | 44% |
| cleanest half of enrollees | 560 | 18 | -0.0033 | [-0.0063, -0.0005] | sig. | 33% |

### ECAPA to the original enrollment

| subset | items | enrollees | clean - noisy | 95% CI (by enrollee) | | enrollees with diff > 0 |
|---|---|---|---|---|---|---|
| all items | 1200 | 36 | -0.0213 | [-0.0287, -0.0140] | sig. | 11% |
| target hi | 240 | 36 | -0.0208 | [-0.0307, -0.0111] | sig. | 31% |
| target ta | 240 | 36 | -0.0240 | [-0.0335, -0.0148] | sig. | 17% |
| target en | 240 | 36 | -0.0302 | [-0.0394, -0.0207] | sig. | 17% |
| target bho | 480 | 36 | -0.0159 | [-0.0252, -0.0068] | sig. | 22% |
| enrollment language hi | 400 | 12 | -0.0232 | [-0.0374, -0.0071] | sig. | 8% |
| enrollment language ta | 400 | 12 | -0.0205 | [-0.0277, -0.0136] | sig. | 0% |
| enrollment language en | 400 | 12 | -0.0204 | [-0.0337, -0.0078] | sig. | 25% |
| female | 600 | 18 | -0.0267 | [-0.0373, -0.0159] | sig. | 6% |
| male | 600 | 18 | -0.0160 | [-0.0251, -0.0069] | sig. | 17% |
| same donor in both arms | 735 | 34 | -0.0177 | [-0.0275, -0.0091] | sig. | 12% |
| different donor | 465 | 27 | -0.0272 | [-0.0347, -0.0186] | sig. | 11% |
| noisiest half of enrollees | 640 | 18 | -0.0261 | [-0.0367, -0.0150] | sig. | 6% |
| cleanest half of enrollees | 560 | 18 | -0.0159 | [-0.0252, -0.0072] | sig. | 17% |

### CER

| subset | items | enrollees | clean - noisy | 95% CI (by enrollee) | | enrollees with diff > 0 |
|---|---|---|---|---|---|---|
| all items | 1200 | 36 | -0.0042 | [-0.0144, +0.0035] | n.s. | 50% |
| target hi | 240 | 36 | +0.0082 | [-0.0021, +0.0181] | n.s. | 64% |
| target ta | 240 | 36 | -0.0225 | [-0.0676, +0.0058] | n.s. | 42% |
| target en | 240 | 36 | -0.0012 | [-0.0032, +0.0005] | n.s. | 14% |
| target bho | 480 | 36 | -0.0027 | [-0.0156, +0.0077] | n.s. | 61% |
| enrollment language hi | 400 | 12 | -0.0020 | [-0.0062, +0.0017] | n.s. | 50% |
| enrollment language ta | 400 | 12 | -0.0016 | [-0.0163, +0.0101] | n.s. | 58% |
| enrollment language en | 400 | 12 | -0.0089 | [-0.0409, +0.0077] | n.s. | 42% |
| female | 600 | 18 | -0.0068 | [-0.0272, +0.0044] | n.s. | 39% |
| male | 600 | 18 | -0.0015 | [-0.0120, +0.0068] | n.s. | 61% |
| same donor in both arms | 735 | 34 | -0.0081 | [-0.0249, +0.0040] | n.s. | 56% |
| different donor | 465 | 27 | +0.0021 | [-0.0041, +0.0081] | n.s. | 33% |
| noisiest half of enrollees | 640 | 18 | -0.0108 | [-0.0305, +0.0025] | n.s. | 44% |
| cleanest half of enrollees | 560 | 18 | +0.0034 | [-0.0017, +0.0080] | n.s. | 56% |

## Does the benefit follow how noisy / how much the denoiser changed the enrollment?

Spearman over 36 enrollees: enrollment speech-to-noise before vs d_WavLM -0.14, vs d_ECAPA +0.30; SNR gain vs d_WavLM -0.25, vs d_ECAPA -0.33

(Per-enrollee table omitted: enrollee ids come from the datasets.)

## Generation time

Output length: noisy 5.29 s, clean 5.15 s (mean)
