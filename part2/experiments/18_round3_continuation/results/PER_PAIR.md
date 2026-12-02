# Round-3 final checkpoints vs the current final model, per language

v4b 720 items; differences = candidate - current final on the same items, 95 % bootstrap CI over items; **better** / *worse* = CI excludes 0 (CER: lower is better). Predicted measures only, no listening test. qualifies = significantly better on >= 1 main measure (WavLM-SV, Whisper CER, P4 naturalness, P4 pronunciation; bho: also main-ASR CER) and significantly worse on none. Many cells x candidates are tested: expect about one false 'better' per 20 tests per measure.

## Per target (output) language

### bho (n = 360 items)

| candidate | WavLM-SV | Whisper CER | main-ASR CER | UTMOS | P4 natural | P4 pron | P4 speaker | qualifies |
|---|---|---|---|---|---|---|---|---|
| current final (value) | 0.960 | 0.203 | 0.137 | 2.618 | - | - | - | |
| c1 conversational 55k | -0.001 | +0.012 *worse* | +0.004 *worse* | +0.013 | - | - | - |  |
| c2 conv+long 50k | +0.000 | +0.001 | +0.004 *worse* | -0.014 | - | - | - |  |
| c3 strong-conv+long 50k | +0.001 | +0.003 | +0.001 | -0.033 | - | - | - |  |
| c4 original-mix+long 55k | +0.001 | -0.003 | +0.003 *worse* | -0.002 | - | - | - |  |
| c5 conv+long from base 50k | -0.000 | +0.001 | +0.006 *worse* | +0.022 | - | - | - |  |
| c6 conv+long no-GOP 55k | +0.000 | +0.012 *worse* | +0.006 *worse* | -0.010 | - | - | - |  |

### en (n = 120 items)

| candidate | WavLM-SV | Whisper CER | main-ASR CER | UTMOS | P4 natural | P4 pron | P4 speaker | qualifies |
|---|---|---|---|---|---|---|---|---|
| current final (value) | 0.959 | 0.003 | 0.003 | 2.694 | - | - | - | |
| c1 conversational 55k | +0.002 | +0.002 | +0.002 | +0.030 | - | - | - |  |
| c2 conv+long 50k | +0.002 | +0.002 | +0.002 | -0.003 | - | - | - |  |
| c3 strong-conv+long 50k | +0.000 | -0.001 | -0.001 | +0.002 | - | - | - |  |
| c4 original-mix+long 55k | +0.000 | -0.001 | -0.001 | -0.036 | - | - | - |  |
| c5 conv+long from base 50k | +0.001 | +0.001 | +0.001 | +0.082 **better** | - | - | - |  |
| c6 conv+long no-GOP 55k | +0.003 **better** | +0.002 | +0.002 | +0.026 | - | - | - | YES |

### hi (n = 120 items)

| candidate | WavLM-SV | Whisper CER | main-ASR CER | UTMOS | P4 natural | P4 pron | P4 speaker | qualifies |
|---|---|---|---|---|---|---|---|---|
| current final (value) | 0.960 | 0.096 | 0.033 | 2.627 | 4.101 | 0.418 | 7.113 | |
| c1 conversational 55k | +0.002 | -0.000 | +0.001 | -0.072 *worse* | -0.009 | -0.009 | +0.016 |  |
| c2 conv+long 50k | -0.000 | +0.001 | +0.003 | -0.067 *worse* | -0.016 | -0.022 | -0.001 |  |
| c3 strong-conv+long 50k | +0.002 | -0.006 | +0.001 | -0.066 | -0.010 | -0.003 | +0.036 |  |
| c4 original-mix+long 55k | +0.001 | +0.004 | +0.004 *worse* | -0.064 *worse* | +0.002 | -0.014 | +0.040 |  |
| c5 conv+long from base 50k | +0.000 | -0.001 | -0.001 | -0.013 | -0.019 | +0.008 | -0.028 |  |
| c6 conv+long no-GOP 55k | +0.001 | +0.002 | +0.005 *worse* | -0.074 *worse* | -0.026 | -0.014 | +0.010 |  |

### ta (n = 120 items)

| candidate | WavLM-SV | Whisper CER | main-ASR CER | UTMOS | P4 natural | P4 pron | P4 speaker | qualifies |
|---|---|---|---|---|---|---|---|---|
| current final (value) | 0.956 | 0.136 | 0.056 | 2.597 | 3.887 | 0.339 | 6.604 | |
| c1 conversational 55k | +0.001 | +0.065 *worse* | +0.004 | -0.009 | +0.008 | +0.000 | +0.021 |  |
| c2 conv+long 50k | -0.000 | +0.011 | +0.003 | -0.006 | -0.015 | +0.028 | +0.101 **better** |  |
| c3 strong-conv+long 50k | -0.001 | +0.008 | +0.004 | -0.031 | -0.003 | +0.028 | -0.105 *worse* |  |
| c4 original-mix+long 55k | -0.001 | +0.013 | +0.003 | -0.014 | +0.020 | +0.038 | -0.055 |  |
| c5 conv+long from base 50k | -0.001 | +0.014 | +0.002 | -0.010 | -0.024 | -0.008 | -0.037 |  |
| c6 conv+long no-GOP 55k | -0.001 | +0.011 | +0.005 *worse* | +0.002 | -0.001 | +0.020 | +0.022 |  |

## Per (enrollment language, target language) pair

### en -> bho (n = 120 items)

| candidate | WavLM-SV | Whisper CER | main-ASR CER | UTMOS | P4 natural | P4 pron | P4 speaker | qualifies |
|---|---|---|---|---|---|---|---|---|
| current final (value) | 0.958 | 0.186 | 0.133 | 2.788 | - | - | - | |
| c1 conversational 55k | -0.000 | +0.015 *worse* | +0.006 *worse* | +0.054 | - | - | - |  |
| c2 conv+long 50k | +0.001 | +0.004 | +0.007 *worse* | -0.002 | - | - | - |  |
| c3 strong-conv+long 50k | +0.003 **better** | +0.013 | +0.002 | -0.027 | - | - | - | YES |
| c4 original-mix+long 55k | +0.001 | -0.006 | +0.006 *worse* | -0.025 | - | - | - |  |
| c5 conv+long from base 50k | +0.003 | +0.002 | +0.010 *worse* | +0.070 **better** | - | - | - |  |
| c6 conv+long no-GOP 55k | +0.000 | +0.006 | +0.009 *worse* | -0.021 | - | - | - |  |

### en -> en (n = 40 items)

| candidate | WavLM-SV | Whisper CER | main-ASR CER | UTMOS | P4 natural | P4 pron | P4 speaker | qualifies |
|---|---|---|---|---|---|---|---|---|
| current final (value) | 0.973 | 0.003 | 0.003 | 2.827 | - | - | - | |
| c1 conversational 55k | +0.002 | +0.005 | +0.005 | +0.054 | - | - | - |  |
| c2 conv+long 50k | +0.001 | +0.004 | +0.004 | -0.024 | - | - | - |  |
| c3 strong-conv+long 50k | -0.001 | -0.001 | -0.001 | +0.049 | - | - | - |  |
| c4 original-mix+long 55k | -0.001 | -0.001 | -0.001 | -0.089 | - | - | - |  |
| c5 conv+long from base 50k | +0.002 | -0.001 | -0.001 | +0.108 | - | - | - |  |
| c6 conv+long no-GOP 55k | +0.000 | +0.004 | +0.004 | +0.069 | - | - | - |  |

### en -> hi (n = 40 items)

| candidate | WavLM-SV | Whisper CER | main-ASR CER | UTMOS | P4 natural | P4 pron | P4 speaker | qualifies |
|---|---|---|---|---|---|---|---|---|
| current final (value) | 0.959 | 0.089 | 0.033 | 2.808 | 4.031 | 0.433 | 7.123 | |
| c1 conversational 55k | -0.001 | +0.007 | +0.002 | -0.110 *worse* | -0.018 | -0.030 | +0.022 |  |
| c2 conv+long 50k | -0.003 | -0.009 | +0.004 | -0.082 | -0.011 | -0.023 | +0.155 **better** |  |
| c3 strong-conv+long 50k | +0.000 | -0.002 | -0.000 | -0.122 | -0.029 | -0.010 | +0.096 |  |
| c4 original-mix+long 55k | -0.001 | -0.003 | +0.004 | -0.144 *worse* | -0.018 | -0.029 | -0.028 |  |
| c5 conv+long from base 50k | -0.001 | +0.006 | +0.000 | -0.031 | -0.021 | -0.017 | -0.021 |  |
| c6 conv+long no-GOP 55k | -0.004 | +0.011 | +0.007 | -0.083 | -0.025 | -0.037 *worse* | +0.006 |  |

### en -> ta (n = 40 items)

| candidate | WavLM-SV | Whisper CER | main-ASR CER | UTMOS | P4 natural | P4 pron | P4 speaker | qualifies |
|---|---|---|---|---|---|---|---|---|
| current final (value) | 0.960 | 0.132 | 0.057 | 2.737 | 3.792 | 0.386 | 6.566 | |
| c1 conversational 55k | -0.005 *worse* | +0.005 | +0.002 | -0.042 | +0.040 | -0.010 | +0.031 |  |
| c2 conv+long 50k | -0.005 | +0.004 | +0.003 | +0.002 | -0.014 | +0.022 | +0.114 |  |
| c3 strong-conv+long 50k | -0.004 | +0.015 | +0.002 | -0.085 | +0.012 | +0.023 | -0.032 |  |
| c4 original-mix+long 55k | -0.002 | +0.024 | -0.000 | -0.087 | +0.036 | +0.099 **better** | -0.018 | YES |
| c5 conv+long from base 50k | -0.004 | +0.019 | -0.002 | +0.022 | -0.027 | +0.008 | +0.093 |  |
| c6 conv+long no-GOP 55k | -0.006 *worse* | +0.003 | +0.002 | +0.010 | +0.004 | +0.018 | +0.062 |  |

### hi -> bho (n = 120 items)

| candidate | WavLM-SV | Whisper CER | main-ASR CER | UTMOS | P4 natural | P4 pron | P4 speaker | qualifies |
|---|---|---|---|---|---|---|---|---|
| current final (value) | 0.964 | 0.207 | 0.136 | 2.635 | - | - | - | |
| c1 conversational 55k | -0.000 | +0.005 | +0.004 | -0.039 | - | - | - |  |
| c2 conv+long 50k | +0.000 | -0.001 | +0.003 | -0.016 | - | - | - |  |
| c3 strong-conv+long 50k | +0.001 | -0.003 | +0.001 | +0.005 | - | - | - |  |
| c4 original-mix+long 55k | +0.001 | -0.012 **better** | +0.004 | +0.010 | - | - | - | YES |
| c5 conv+long from base 50k | -0.000 | +0.001 | +0.001 | +0.026 | - | - | - |  |
| c6 conv+long no-GOP 55k | +0.001 | +0.001 | +0.004 | -0.003 | - | - | - |  |

### hi -> en (n = 40 items)

| candidate | WavLM-SV | Whisper CER | main-ASR CER | UTMOS | P4 natural | P4 pron | P4 speaker | qualifies |
|---|---|---|---|---|---|---|---|---|
| current final (value) | 0.960 | 0.001 | 0.001 | 2.698 | - | - | - | |
| c1 conversational 55k | +0.002 | +0.003 | +0.003 | +0.050 | - | - | - |  |
| c2 conv+long 50k | +0.002 | +0.000 | +0.000 | +0.035 | - | - | - |  |
| c3 strong-conv+long 50k | -0.001 | +0.000 | +0.000 | +0.013 | - | - | - |  |
| c4 original-mix+long 55k | -0.001 | +0.000 | +0.000 | -0.035 | - | - | - |  |
| c5 conv+long from base 50k | -0.003 | +0.001 | +0.001 | +0.113 **better** | - | - | - |  |
| c6 conv+long no-GOP 55k | +0.002 | +0.003 | +0.003 | +0.048 | - | - | - |  |

### hi -> hi (n = 40 items)

| candidate | WavLM-SV | Whisper CER | main-ASR CER | UTMOS | P4 natural | P4 pron | P4 speaker | qualifies |
|---|---|---|---|---|---|---|---|---|
| current final (value) | 0.965 | 0.093 | 0.031 | 2.658 | 4.131 | 0.418 | 7.642 | |
| c1 conversational 55k | +0.002 | -0.000 | +0.001 | -0.002 | -0.016 | -0.008 | +0.082 |  |
| c2 conv+long 50k | +0.001 | -0.002 | +0.002 | +0.009 | -0.014 | -0.018 | -0.130 |  |
| c3 strong-conv+long 50k | +0.001 | -0.016 | +0.003 | -0.029 | +0.000 | +0.001 | -0.021 |  |
| c4 original-mix+long 55k | -0.001 | +0.001 | +0.006 *worse* | -0.049 | +0.002 | -0.003 | +0.130 |  |
| c5 conv+long from base 50k | +0.001 | -0.004 | +0.001 | -0.056 | -0.042 | -0.001 | -0.125 |  |
| c6 conv+long no-GOP 55k | +0.003 | +0.003 | +0.005 *worse* | -0.129 *worse* | -0.028 | -0.022 | +0.038 |  |

### hi -> ta (n = 40 items)

| candidate | WavLM-SV | Whisper CER | main-ASR CER | UTMOS | P4 natural | P4 pron | P4 speaker | qualifies |
|---|---|---|---|---|---|---|---|---|
| current final (value) | 0.957 | 0.122 | 0.050 | 2.671 | 3.935 | 0.396 | 6.578 | |
| c1 conversational 55k | +0.003 | +0.027 *worse* | +0.008 | +0.054 | -0.030 | -0.014 | +0.008 |  |
| c2 conv+long 50k | +0.003 | +0.023 | +0.006 *worse* | -0.032 | -0.027 | +0.030 | +0.166 **better** |  |
| c3 strong-conv+long 50k | -0.001 | +0.004 | +0.006 | +0.028 | -0.014 | +0.027 | -0.091 |  |
| c4 original-mix+long 55k | +0.000 | +0.011 | +0.010 *worse* | +0.025 | +0.005 | +0.001 | -0.123 |  |
| c5 conv+long from base 50k | +0.001 | +0.025 *worse* | +0.006 | +0.034 | -0.044 *worse* | -0.070 | -0.180 *worse* |  |
| c6 conv+long no-GOP 55k | +0.002 | +0.030 *worse* | +0.013 *worse* | -0.012 | -0.037 | -0.006 | +0.029 |  |

### ta -> bho (n = 120 items)

| candidate | WavLM-SV | Whisper CER | main-ASR CER | UTMOS | P4 natural | P4 pron | P4 speaker | qualifies |
|---|---|---|---|---|---|---|---|---|
| current final (value) | 0.957 | 0.215 | 0.141 | 2.432 | - | - | - | |
| c1 conversational 55k | -0.003 | +0.016 *worse* | +0.003 | +0.025 | - | - | - |  |
| c2 conv+long 50k | -0.001 | -0.000 | +0.004 | -0.024 | - | - | - |  |
| c3 strong-conv+long 50k | -0.002 | -0.002 | +0.001 | -0.076 *worse* | - | - | - |  |
| c4 original-mix+long 55k | -0.001 | +0.007 | +0.000 | +0.010 | - | - | - |  |
| c5 conv+long from base 50k | -0.003 *worse* | -0.001 | +0.006 | -0.031 | - | - | - |  |
| c6 conv+long no-GOP 55k | -0.001 | +0.028 *worse* | +0.004 | -0.007 | - | - | - |  |

### ta -> en (n = 40 items)

| candidate | WavLM-SV | Whisper CER | main-ASR CER | UTMOS | P4 natural | P4 pron | P4 speaker | qualifies |
|---|---|---|---|---|---|---|---|---|
| current final (value) | 0.944 | 0.003 | 0.003 | 2.556 | - | - | - | |
| c1 conversational 55k | +0.003 | -0.001 | -0.001 | -0.014 | - | - | - |  |
| c2 conv+long 50k | +0.002 | +0.001 | +0.001 | -0.021 | - | - | - |  |
| c3 strong-conv+long 50k | +0.003 | -0.001 | -0.001 | -0.057 | - | - | - |  |
| c4 original-mix+long 55k | +0.003 | -0.001 | -0.001 | +0.016 | - | - | - |  |
| c5 conv+long from base 50k | +0.003 | +0.002 | +0.002 | +0.026 | - | - | - |  |
| c6 conv+long no-GOP 55k | +0.008 **better** | -0.001 | -0.001 | -0.038 | - | - | - | YES |

### ta -> hi (n = 40 items)

| candidate | WavLM-SV | Whisper CER | main-ASR CER | UTMOS | P4 natural | P4 pron | P4 speaker | qualifies |
|---|---|---|---|---|---|---|---|---|
| current final (value) | 0.956 | 0.104 | 0.035 | 2.415 | 4.142 | 0.403 | 6.574 | |
| c1 conversational 55k | +0.004 | -0.008 | -0.001 | -0.104 *worse* | +0.008 | +0.011 | -0.055 |  |
| c2 conv+long 50k | +0.001 | +0.015 | +0.002 | -0.127 *worse* | -0.022 | -0.024 | -0.027 |  |
| c3 strong-conv+long 50k | +0.003 | -0.001 | +0.001 | -0.046 | -0.001 | +0.001 | +0.032 |  |
| c4 original-mix+long 55k | +0.004 | +0.013 | +0.001 | +0.000 | +0.024 | -0.010 | +0.020 |  |
| c5 conv+long from base 50k | +0.002 | -0.005 | -0.003 | +0.048 | +0.005 | +0.042 **better** | +0.063 | YES |
| c6 conv+long no-GOP 55k | +0.003 | -0.007 | +0.002 | -0.011 | -0.027 | +0.017 | -0.015 |  |

### ta -> ta (n = 40 items)

| candidate | WavLM-SV | Whisper CER | main-ASR CER | UTMOS | P4 natural | P4 pron | P4 speaker | qualifies |
|---|---|---|---|---|---|---|---|---|
| current final (value) | 0.951 | 0.154 | 0.061 | 2.384 | 3.935 | 0.236 | 6.667 | |
| c1 conversational 55k | +0.006 **better** | +0.162 | +0.002 | -0.038 | +0.014 | +0.025 | +0.025 | YES |
| c2 conv+long 50k | +0.001 | +0.006 | -0.001 | +0.012 | -0.003 | +0.033 | +0.023 |  |
| c3 strong-conv+long 50k | +0.002 | +0.004 | +0.003 | -0.035 | -0.007 | +0.033 | -0.192 *worse* |  |
| c4 original-mix+long 55k | -0.000 | +0.002 | +0.000 | +0.021 | +0.018 | +0.015 | -0.024 |  |
| c5 conv+long from base 50k | +0.001 | -0.002 | +0.003 | -0.086 | -0.001 | +0.037 | -0.025 |  |
| c6 conv+long no-GOP 55k | +0.002 | +0.001 | +0.001 | +0.006 | +0.030 | +0.048 | -0.023 |  |

## Cells where a candidate qualifies

- ta -> ta: c1 conversational 55k (better on 1 main measure(s))
- en -> bho: c3 strong-conv+long 50k (better on 1 main measure(s))
- en -> ta: c4 original-mix+long 55k (better on 1 main measure(s))
- hi -> bho: c4 original-mix+long 55k (better on 1 main measure(s))
- ta -> hi: c5 conv+long from base 50k (better on 1 main measure(s))
- ta -> en: c6 conv+long no-GOP 55k (better on 1 main measure(s))

Per target language:
- en: c6 conv+long no-GOP 55k
