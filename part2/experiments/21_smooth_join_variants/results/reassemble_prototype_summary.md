# Re-assembly of the bridge's multi-chunk clips: long breaks and loudness at breaks

Clips: 376; breaks: 436 per variant; clips with usable room tone: 86% (others have an inaudible floor < -65.0 dBFS -> zero fill)

Target audible gaps: {'major': 0.5, 'minor': 0.25, 'word': 0.1} (model's own pauses: p50 0.12 / p75 0.24 / p90 0.51 s)

## Gaps and dropouts, all breaks

                         n  gap_med  gap_p90  gap_gt1s  dropout
variant                                                        
V0_original          436.0    0.570    0.905     0.076    0.828
V1_trim              436.0    0.440    0.500     0.000    0.693
V2_trim_tone         436.0    0.425    0.500     0.000    0.000
V3_trim_tone_level   436.0    0.405    0.500     0.002    0.000
V4_trim_tone_smooth  436.0    0.430    0.500     0.000    0.000

## Loudness jump across the break: median dB / share |jump| > 3 dB / share > 6 dB

(V4 is tuned on the 1 s window only; 0.5 s and 2 s are held-out checks. Baseline n=5399)

                                    0.5 s window      1.0 s window      2.0 s window
V0_original                    +2.93 / 55% / 20%  +1.67 / 33% / 7%  +0.79 / 14% / 2%
V1_trim                        +2.92 / 54% / 20%  +1.68 / 33% / 7%  +0.79 / 14% / 2%
V2_trim_tone                   +2.93 / 55% / 20%  +1.68 / 33% / 7%  +0.79 / 14% / 2%
V3_trim_tone_level             +3.07 / 55% / 19%  +1.79 / 31% / 6%  +0.88 / 11% / 0%
V4_trim_tone_smooth             +2.15 / 36% / 8%  +1.08 / 11% / 1%   +0.51 / 7% / 1%
(baseline) model's own pauses   +1.14 / 35% / 9%  +0.55 / 20% / 2%  +0.15 / 10% / 0%

## Gap by break kind (s)

            gap_med                                                                 gap_p90                                                            
variant V0_original V1_trim V2_trim_tone V3_trim_tone_level V4_trim_tone_smooth V0_original V1_trim V2_trim_tone V3_trim_tone_level V4_trim_tone_smooth
kind                                                                                                                                                   
major          0.60    0.50         0.50               0.50                0.49        0.89    0.50         0.50               0.50                0.50
minor          0.52    0.25         0.25               0.25                0.24        1.02    0.25         0.25               0.25                0.25
word           0.44    0.10         0.10               0.10                0.09        0.75    0.10         0.10               0.10                0.10

## Clip length change vs original (s, median per clip)

V1_trim: -0.53 V2_trim_tone: -0.53 V3_trim_tone_level: -0.53 V4_trim_tone_smooth: -0.53

## Listening sample: 32 clips in out/ab/ (worst gap / worst jump / most dropouts / random, 8 each); each folder has V0..V4 wavs + info.json (join times, chunk gains)
