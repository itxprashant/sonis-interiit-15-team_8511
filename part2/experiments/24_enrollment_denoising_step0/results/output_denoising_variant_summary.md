# Option 2: DeepFilterNet 3 on the bridged output (after V4)

Clips: 32; audio 880 s; CPU time for both variants 117 s (real-time factor 0.07 per variant)

Change vs V4 per clip (dB): median [10th - 90th percentile]. Floor = non-speech frames, speech = speech frames, HF = 4-8 kHz energy of speech frames.

## V5_dfn_full
- background floor: -2.3 dB [-5.9 to -0.6]
- speech level: -0.2 dB [-0.6 to -0.2]
- speech 4-8 kHz: -0.2 dB [-0.8 to -0.2]
- speech-to-background: 26.5 -> 30.4 dB (median)
- clips peaking >= 0.99: 0

## V6_dfn_lim15
- background floor: -2.0 dB [-4.9 to -0.5]
- speech level: -0.2 dB [-0.5 to -0.2]
- speech 4-8 kHz: -0.2 dB [-0.6 to -0.2]
- speech-to-background: 26.5 -> 30.0 dB (median)
- clips peaking >= 0.99: 0

Noisiest clips (V4 speech-to-background < 30 dB, n=21): speech 4-8 kHz change, full / limited: -0.2, -0.2 dB

## Correction: noise measured on pure background (break centres, V4 room tone)
The "background floor" above averages all non-speech frames, including breaths and soft word endings that a denoiser
keeps, so it understates the effect. Measured on the centre 60 ms of each break (pure background), n=39:
- V5_dfn_full: -8.5 dB median [-30.0 to -0.9]; 10th-percentile frame level -7.3 dB
- V6_dfn_lim15: -6.2 dB median [-14.1 to -0.7]; 10th-percentile frame level -5.6 dB
Per voice (V5): large on hiss-like, mid-frequency backgrounds (down to -33 dB for one voice), small where the background is mostly below 1.5 kHz (-0.6 to -2 dB).
