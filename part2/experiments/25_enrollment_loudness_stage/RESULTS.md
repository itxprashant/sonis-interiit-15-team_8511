# 25 -- Results (24 Hindi + English dev enrollments; aggregates; per-file tables omitted: enrollee ids come from datasets)

| measure | value |
|---|---|
| final vs original integrated loudness | equal in 24 of 24 files (change +0.00 LU; none lower) |
| phrase stage | 59 phrases reduced in 24 of 24 files; median 1.28 dB, max 6.86 dB; 19 phrases >= 2 dB (12 files) |
| event stage | 48 events in 14 of 24 files; duration median 90 ms (max 220); reduction median 4.7 dB, max 9.7 dB |
| make-up gain | median 1.82 dB, mean 2.69, max 9.41; 7 files >= 3 dB |
| limiter | needed in 15 files; reduction median 0.8 dB, max 4.2 dB; samples limited median 0.9 %, max 8.7 % |
| speech windows at least as loud as the original | 63 % in a median file; 1.7 % (max 13.8 %) more than 3 dB quieter |
| files changed significantly (gain >= 3 dB, limiter >= 1 dB or >= 10 % of windows lowered > 3 dB) | 12 of 24 |

Speaker similarity (WavLM-SV cosine to the original enrollment, peak-normalised loading as in the project):

| version | mean | min |
|---|---|---|
| denoised | 0.9943 | 0.9437 |
| phrase stage | 0.9941 | 0.9430 |
| event stage | 0.9940 | 0.9430 |
| final | 0.9940 | 0.9430 |

Paired, version - denoised: phrase -0.00018 [-0.00033, -0.00006], event -0.00028 [-0.00055, -0.00005], final -0.00028
[-0.00058, -0.00004] (bootstrap over files). The denoising costs ~20x more (-0.0057). Controls: a pure gain gives exactly
1.00000 under the project's loading; different speakers of the same gender average 0.866 (max 0.989), so the metric cannot
resolve subtle colouring. No listening-test numbers; the team listened to the comparison folders and kept the stage.
