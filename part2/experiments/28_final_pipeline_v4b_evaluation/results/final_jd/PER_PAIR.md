# Round-3 final checkpoints vs the current final model, per language

v4b 720 items; differences = candidate - current final on the same items, 95 % bootstrap CI over items; **better** / *worse* = CI excludes 0 (CER: lower is better). Predicted measures only, no listening test. qualifies = significantly better on >= 1 main measure (WavLM-SV, Whisper CER, P4 naturalness, P4 pronunciation; bho: also main-ASR CER) and significantly worse on none. Many cells x candidates are tested: expect about one false 'better' per 20 tests per measure.

## Per target (output) language

### bho (n = 360 items)

| candidate | WavLM-SV | Whisper CER | main-ASR CER | UTMOS | P4 natural | P4 pron | P4 speaker | qualifies |
|---|---|---|---|---|---|---|---|---|
| current final (value) | 0.960 | 0.203 | 0.137 | 2.618 | - | - | - | |
| FINAL: denoise + joined prompt | -0.005 *worse* | -0.000 | -0.000 | +0.055 **better** | - | - | - |  |

### en (n = 120 items)

| candidate | WavLM-SV | Whisper CER | main-ASR CER | UTMOS | P4 natural | P4 pron | P4 speaker | qualifies |
|---|---|---|---|---|---|---|---|---|
| current final (value) | 0.959 | 0.003 | 0.003 | 2.694 | - | - | - | |
| FINAL: denoise + joined prompt | -0.005 *worse* | +0.010 *worse* | +0.010 *worse* | +0.062 | - | - | - |  |

### hi (n = 120 items)

| candidate | WavLM-SV | Whisper CER | main-ASR CER | UTMOS | P4 natural | P4 pron | P4 speaker | qualifies |
|---|---|---|---|---|---|---|---|---|
| current final (value) | 0.960 | 0.096 | 0.033 | 2.627 | 4.101 | 0.418 | 7.113 | |
| FINAL: denoise + joined prompt | -0.006 *worse* | +0.003 | +0.001 | +0.051 | -0.244 *worse* | -0.009 | -0.887 *worse* |  |

### ta (n = 120 items)

| candidate | WavLM-SV | Whisper CER | main-ASR CER | UTMOS | P4 natural | P4 pron | P4 speaker | qualifies |
|---|---|---|---|---|---|---|---|---|
| current final (value) | 0.956 | 0.136 | 0.056 | 2.597 | 3.887 | 0.339 | 6.604 | |
| FINAL: denoise + joined prompt | -0.008 *worse* | +0.005 | +0.005 | +0.088 **better** | -0.125 *worse* | +0.072 **better** | -0.800 *worse* |  |

## Per (enrollment language, target language) pair

### en -> bho (n = 120 items)

| candidate | WavLM-SV | Whisper CER | main-ASR CER | UTMOS | P4 natural | P4 pron | P4 speaker | qualifies |
|---|---|---|---|---|---|---|---|---|
| current final (value) | 0.958 | 0.186 | 0.133 | 2.788 | - | - | - | |
| FINAL: denoise + joined prompt | -0.002 | -0.000 | +0.001 | -0.112 *worse* | - | - | - |  |

### en -> en (n = 40 items)

| candidate | WavLM-SV | Whisper CER | main-ASR CER | UTMOS | P4 natural | P4 pron | P4 speaker | qualifies |
|---|---|---|---|---|---|---|---|---|
| current final (value) | 0.973 | 0.003 | 0.003 | 2.827 | - | - | - | |
| FINAL: denoise + joined prompt | -0.001 | -0.002 | -0.002 | -0.118 | - | - | - |  |

### en -> hi (n = 40 items)

| candidate | WavLM-SV | Whisper CER | main-ASR CER | UTMOS | P4 natural | P4 pron | P4 speaker | qualifies |
|---|---|---|---|---|---|---|---|---|
| current final (value) | 0.959 | 0.089 | 0.033 | 2.808 | 4.031 | 0.433 | 7.123 | |
| FINAL: denoise + joined prompt | -0.002 | +0.002 | +0.006 | -0.214 *worse* | -0.132 *worse* | -0.005 | -0.920 *worse* |  |

### en -> ta (n = 40 items)

| candidate | WavLM-SV | Whisper CER | main-ASR CER | UTMOS | P4 natural | P4 pron | P4 speaker | qualifies |
|---|---|---|---|---|---|---|---|---|
| current final (value) | 0.960 | 0.132 | 0.057 | 2.737 | 3.792 | 0.386 | 6.566 | |
| FINAL: denoise + joined prompt | -0.003 | -0.002 | -0.002 | -0.224 *worse* | -0.072 *worse* | +0.042 | -0.697 *worse* |  |

### hi -> bho (n = 120 items)

| candidate | WavLM-SV | Whisper CER | main-ASR CER | UTMOS | P4 natural | P4 pron | P4 speaker | qualifies |
|---|---|---|---|---|---|---|---|---|
| current final (value) | 0.964 | 0.207 | 0.136 | 2.635 | - | - | - | |
| FINAL: denoise + joined prompt | -0.003 *worse* | -0.008 | +0.005 | +0.134 **better** | - | - | - |  |

### hi -> en (n = 40 items)

| candidate | WavLM-SV | Whisper CER | main-ASR CER | UTMOS | P4 natural | P4 pron | P4 speaker | qualifies |
|---|---|---|---|---|---|---|---|---|
| current final (value) | 0.960 | 0.001 | 0.001 | 2.698 | - | - | - | |
| FINAL: denoise + joined prompt | -0.008 | +0.023 *worse* | +0.023 *worse* | +0.147 | - | - | - |  |

### hi -> hi (n = 40 items)

| candidate | WavLM-SV | Whisper CER | main-ASR CER | UTMOS | P4 natural | P4 pron | P4 speaker | qualifies |
|---|---|---|---|---|---|---|---|---|
| current final (value) | 0.965 | 0.093 | 0.031 | 2.658 | 4.131 | 0.418 | 7.642 | |
| FINAL: denoise + joined prompt | -0.006 *worse* | +0.004 | -0.001 | +0.151 **better** | -0.299 *worse* | -0.001 | -0.920 *worse* |  |

### hi -> ta (n = 40 items)

| candidate | WavLM-SV | Whisper CER | main-ASR CER | UTMOS | P4 natural | P4 pron | P4 speaker | qualifies |
|---|---|---|---|---|---|---|---|---|
| current final (value) | 0.957 | 0.122 | 0.050 | 2.671 | 3.935 | 0.396 | 6.578 | |
| FINAL: denoise + joined prompt | -0.010 *worse* | +0.014 | +0.003 | +0.223 **better** | -0.096 *worse* | +0.046 | -1.048 *worse* |  |

### ta -> bho (n = 120 items)

| candidate | WavLM-SV | Whisper CER | main-ASR CER | UTMOS | P4 natural | P4 pron | P4 speaker | qualifies |
|---|---|---|---|---|---|---|---|---|
| current final (value) | 0.957 | 0.215 | 0.141 | 2.432 | - | - | - | |
| FINAL: denoise + joined prompt | -0.009 *worse* | +0.008 | -0.006 **better** | +0.143 **better** | - | - | - |  |

### ta -> en (n = 40 items)

| candidate | WavLM-SV | Whisper CER | main-ASR CER | UTMOS | P4 natural | P4 pron | P4 speaker | qualifies |
|---|---|---|---|---|---|---|---|---|
| current final (value) | 0.944 | 0.003 | 0.003 | 2.556 | - | - | - | |
| FINAL: denoise + joined prompt | -0.007 | +0.009 | +0.009 | +0.156 | - | - | - |  |

### ta -> hi (n = 40 items)

| candidate | WavLM-SV | Whisper CER | main-ASR CER | UTMOS | P4 natural | P4 pron | P4 speaker | qualifies |
|---|---|---|---|---|---|---|---|---|
| current final (value) | 0.956 | 0.104 | 0.035 | 2.415 | 4.142 | 0.403 | 6.574 | |
| FINAL: denoise + joined prompt | -0.011 *worse* | +0.004 | -0.001 | +0.217 **better** | -0.301 *worse* | -0.023 | -0.822 *worse* |  |

### ta -> ta (n = 40 items)

| candidate | WavLM-SV | Whisper CER | main-ASR CER | UTMOS | P4 natural | P4 pron | P4 speaker | qualifies |
|---|---|---|---|---|---|---|---|---|
| current final (value) | 0.951 | 0.154 | 0.061 | 2.384 | 3.935 | 0.236 | 6.667 | |
| FINAL: denoise + joined prompt | -0.012 *worse* | +0.002 | +0.013 | +0.264 **better** | -0.207 *worse* | +0.128 **better** | -0.655 *worse* |  |

## Cells where a candidate qualifies

- none

Per target language:
- none
