# Part 2: PS automatic measures (ratios to the real recordings)

Items: 60. Bootstrap: PS Appendix A, seed 0, 1000 replicates, positions 24 / 974; each language resampled under its own key with the same draws for every system and the real recordings. Tools: microsoft/wavlm-base-plus-sv (cosine, enrollment vs clip), openai/whisper-large-v3 (language forced; CER after NFC, lowercase, punctuation removed, whitespace collapsed). Ratios kept in [0, 1]; a reference value <= 0 is replaced by the system's own value.

## Points

| system | measure | points [95 % CI] | mean ratio | languages | items | missing outputs | baseline points [95 % CI] | system - baseline [95 % CI] |
|---|---|---|---|---|---|---|---|---|
| final | speaker_similarity | 1.999 [1.988, 2.000] | 0.999 | 3 | 60 | 0 | 1.999 [1.993, 2.000] | -0.0001 [-0.0094, 0.0040] |
| final | intelligibility | 1.499 [1.497, 1.500] | 0.999 | 3 | 60 | 0 | 1.497 [1.486, 1.500] | 0.0026 [-0.0004, 0.0118] |

## Per language

| system | measure | language | n | system value [95 % CI] | real recordings [95 % CI] | ratio [95 % CI] | baseline ratio [95 % CI] | ratio diff [95 % CI] |
|---|---|---|---|---|---|---|---|---|
| final | speaker_similarity (mean cosine) | hi | 20 | 0.958 [0.950, 0.965] | 0.959 [0.948, 0.969] | 0.999 [0.990, 1.000] | 0.998 [0.990, 1.000] | 0.0003 [-0.0072, 0.0072] |
| final | speaker_similarity (mean cosine) | ta | 20 | 0.964 [0.954, 0.972] | 0.964 [0.960, 0.969] | 0.999 [0.989, 1.000] | 1.000 [0.997, 1.000] | -0.0005 [-0.0094, 0.0000] |
| final | speaker_similarity (mean cosine) | en | 20 | 0.967 [0.962, 0.971] | 0.966 [0.960, 0.972] | 1.000 [0.993, 1.000] | 1.000 [0.999, 1.000] | 0.0000 [-0.0066, 0.0000] |
| final | intelligibility (mean CER) | hi | 20 | 0.032 [0.021, 0.045] | 0.084 [0.058, 0.110] | 1.000 [1.000, 1.000] | 1.000 [0.991, 1.000] | 0.0000 [0.0000, 0.0092] |
| final | intelligibility (mean CER) | ta | 20 | 0.026 [0.014, 0.040] | 0.038 [0.022, 0.054] | 1.000 [0.996, 1.000] | 0.997 [0.980, 1.000] | 0.0031 [0.0000, 0.0187] |
| final | intelligibility (mean CER) | en | 20 | 0.005 [0.001, 0.010] | 0.003 [0.001, 0.006] | 0.998 [0.996, 1.000] | 0.996 [0.990, 1.000] | 0.0021 [-0.0015, 0.0085] |
