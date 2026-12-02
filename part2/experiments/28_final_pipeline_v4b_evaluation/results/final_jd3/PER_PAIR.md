# Round-3 final checkpoints vs the current final model, per language

v4b 720 items; differences = candidate - current final on the same items, 95 % bootstrap CI over items; **better** / *worse* = CI excludes 0 (CER: lower is better). Predicted measures only, no listening test. qualifies = significantly better on >= 1 main measure (WavLM-SV, Whisper CER, P4 naturalness, P4 pronunciation; bho: also main-ASR CER) and significantly worse on none. Many cells x candidates are tested: expect about one false 'better' per 20 tests per measure.

## Per target (output) language

### bho (n = 360 items)

| candidate | WavLM-SV | Whisper CER | main-ASR CER | UTMOS | P4 natural | P4 pron | P4 speaker | qualifies |
|---|---|---|---|---|---|---|---|---|
| current final (value) | 0.960 | 0.203 | 0.137 | 2.618 | - | - | - | |
| FINAL: denoise + joined prompt + c3 50k | -0.005 *worse* | +0.006 | +0.011 *worse* | -0.024 | - | - | - |  |

### en (n = 120 items)

| candidate | WavLM-SV | Whisper CER | main-ASR CER | UTMOS | P4 natural | P4 pron | P4 speaker | qualifies |
|---|---|---|---|---|---|---|---|---|
| current final (value) | 0.959 | 0.003 | 0.003 | 2.694 | - | - | - | |
| FINAL: denoise + joined prompt + c3 50k | -0.009 *worse* | +0.006 *worse* | +0.006 *worse* | +0.031 | - | - | - |  |

### hi (n = 120 items)

| candidate | WavLM-SV | Whisper CER | main-ASR CER | UTMOS | P4 natural | P4 pron | P4 speaker | qualifies |
|---|---|---|---|---|---|---|---|---|
| current final (value) | 0.960 | 0.096 | 0.033 | 2.627 | 4.101 | 0.418 | 7.113 | |
| FINAL: denoise + joined prompt + c3 50k | -0.007 *worse* | +0.006 | -0.001 | -0.006 | -0.255 *worse* | -0.002 | -0.866 *worse* |  |

### ta (n = 120 items)

| candidate | WavLM-SV | Whisper CER | main-ASR CER | UTMOS | P4 natural | P4 pron | P4 speaker | qualifies |
|---|---|---|---|---|---|---|---|---|
| current final (value) | 0.956 | 0.136 | 0.056 | 2.597 | 3.887 | 0.339 | 6.604 | |
| FINAL: denoise + joined prompt + c3 50k | -0.012 *worse* | +0.005 | +0.009 *worse* | +0.018 | -0.130 *worse* | +0.004 | -0.618 *worse* |  |

## Per (enrollment language, target language) pair

### en -> bho (n = 120 items)

| candidate | WavLM-SV | Whisper CER | main-ASR CER | UTMOS | P4 natural | P4 pron | P4 speaker | qualifies |
|---|---|---|---|---|---|---|---|---|
| current final (value) | 0.958 | 0.186 | 0.133 | 2.788 | - | - | - | |
| FINAL: denoise + joined prompt + c3 50k | +0.001 | +0.021 *worse* | +0.017 *worse* | -0.266 *worse* | - | - | - |  |

### en -> en (n = 40 items)

| candidate | WavLM-SV | Whisper CER | main-ASR CER | UTMOS | P4 natural | P4 pron | P4 speaker | qualifies |
|---|---|---|---|---|---|---|---|---|
| current final (value) | 0.973 | 0.003 | 0.003 | 2.827 | - | - | - | |
| FINAL: denoise + joined prompt + c3 50k | -0.006 *worse* | -0.001 | -0.001 | -0.183 *worse* | - | - | - |  |

### en -> hi (n = 40 items)

| candidate | WavLM-SV | Whisper CER | main-ASR CER | UTMOS | P4 natural | P4 pron | P4 speaker | qualifies |
|---|---|---|---|---|---|---|---|---|
| current final (value) | 0.959 | 0.089 | 0.033 | 2.808 | 4.031 | 0.433 | 7.123 | |
| FINAL: denoise + joined prompt + c3 50k | -0.001 | +0.015 | +0.002 | -0.319 *worse* | -0.196 *worse* | -0.025 | -0.794 *worse* |  |

### en -> ta (n = 40 items)

| candidate | WavLM-SV | Whisper CER | main-ASR CER | UTMOS | P4 natural | P4 pron | P4 speaker | qualifies |
|---|---|---|---|---|---|---|---|---|
| current final (value) | 0.960 | 0.132 | 0.057 | 2.737 | 3.792 | 0.386 | 6.566 | |
| FINAL: denoise + joined prompt + c3 50k | -0.013 *worse* | -0.005 | -0.004 | -0.289 *worse* | -0.084 *worse* | -0.013 | -0.505 *worse* |  |

### hi -> bho (n = 120 items)

| candidate | WavLM-SV | Whisper CER | main-ASR CER | UTMOS | P4 natural | P4 pron | P4 speaker | qualifies |
|---|---|---|---|---|---|---|---|---|
| current final (value) | 0.964 | 0.207 | 0.136 | 2.635 | - | - | - | |
| FINAL: denoise + joined prompt + c3 50k | -0.007 *worse* | +0.009 | +0.023 *worse* | +0.095 **better** | - | - | - |  |

### hi -> en (n = 40 items)

| candidate | WavLM-SV | Whisper CER | main-ASR CER | UTMOS | P4 natural | P4 pron | P4 speaker | qualifies |
|---|---|---|---|---|---|---|---|---|
| current final (value) | 0.960 | 0.001 | 0.001 | 2.698 | - | - | - | |
| FINAL: denoise + joined prompt + c3 50k | -0.005 | +0.012 *worse* | +0.012 *worse* | +0.129 | - | - | - |  |

### hi -> hi (n = 40 items)

| candidate | WavLM-SV | Whisper CER | main-ASR CER | UTMOS | P4 natural | P4 pron | P4 speaker | qualifies |
|---|---|---|---|---|---|---|---|---|
| current final (value) | 0.965 | 0.093 | 0.031 | 2.658 | 4.131 | 0.418 | 7.642 | |
| FINAL: denoise + joined prompt + c3 50k | -0.007 *worse* | +0.008 | -0.001 | +0.102 | -0.302 *worse* | +0.018 | -0.853 *worse* |  |

### hi -> ta (n = 40 items)

| candidate | WavLM-SV | Whisper CER | main-ASR CER | UTMOS | P4 natural | P4 pron | P4 speaker | qualifies |
|---|---|---|---|---|---|---|---|---|
| current final (value) | 0.957 | 0.122 | 0.050 | 2.671 | 3.935 | 0.396 | 6.578 | |
| FINAL: denoise + joined prompt + c3 50k | -0.012 *worse* | +0.008 | +0.005 | +0.137 **better** | -0.102 *worse* | -0.038 | -0.810 *worse* |  |

### ta -> bho (n = 120 items)

| candidate | WavLM-SV | Whisper CER | main-ASR CER | UTMOS | P4 natural | P4 pron | P4 speaker | qualifies |
|---|---|---|---|---|---|---|---|---|
| current final (value) | 0.957 | 0.215 | 0.141 | 2.432 | - | - | - | |
| FINAL: denoise + joined prompt + c3 50k | -0.009 *worse* | -0.011 | -0.008 **better** | +0.099 **better** | - | - | - |  |

### ta -> en (n = 40 items)

| candidate | WavLM-SV | Whisper CER | main-ASR CER | UTMOS | P4 natural | P4 pron | P4 speaker | qualifies |
|---|---|---|---|---|---|---|---|---|
| current final (value) | 0.944 | 0.003 | 0.003 | 2.556 | - | - | - | |
| FINAL: denoise + joined prompt + c3 50k | -0.016 *worse* | +0.008 | +0.008 | +0.147 | - | - | - |  |

### ta -> hi (n = 40 items)

| candidate | WavLM-SV | Whisper CER | main-ASR CER | UTMOS | P4 natural | P4 pron | P4 speaker | qualifies |
|---|---|---|---|---|---|---|---|---|
| current final (value) | 0.956 | 0.104 | 0.035 | 2.415 | 4.142 | 0.403 | 6.574 | |
| FINAL: denoise + joined prompt + c3 50k | -0.013 *worse* | -0.004 | -0.002 | +0.199 **better** | -0.268 *worse* | -0.001 | -0.952 *worse* |  |

### ta -> ta (n = 40 items)

| candidate | WavLM-SV | Whisper CER | main-ASR CER | UTMOS | P4 natural | P4 pron | P4 speaker | qualifies |
|---|---|---|---|---|---|---|---|---|
| current final (value) | 0.951 | 0.154 | 0.061 | 2.384 | 3.935 | 0.236 | 6.667 | |
| FINAL: denoise + joined prompt + c3 50k | -0.011 *worse* | +0.013 | +0.025 *worse* | +0.206 **better** | -0.203 *worse* | +0.064 | -0.540 *worse* |  |

## Cells where a candidate qualifies

- none

Per target language:
- none
