# N4 n4_ta_v1

Exploratory probe, one seed per (reply, voice, arm), no gate and no verdict. Differences are paired per reply, mean [95% bootstrap over replies, 10,000 resamples, seed 4] (+n / -n = replies up / down). A measured effect is not a naturalness claim: the listeners' pack decides.

## N4: B with member_k_pvcmix_ta (prompt as served) against B with member_k_zeroshot (enrollment only)

| voice | clips | pitch span per phrase (st) | energy span per phrase (dB) | facts heard | ECAPA to the enrollment | clips under 0.5 |
|---|---|---|---|---|---|---|
| member_k_pvcmix_ta | 36 | 6.13 | 26.40 | 60/66 | 0.809 | 0 |
| member_k_zeroshot | 36 | 5.06 | 22.87 | 65/66 | 0.848 | 0 |

member_k_zeroshot - member_k_pvcmix_ta, paired per reply (mean [95% bootstrap]):

| measure | difference |
|---|---|
| pitch_span_st | -1.062 [-1.643, -0.488] (n=36, +8/−28) |
| energy_span_db | -3.533 [-4.632, -2.486] (n=36, +3/−33) |
| facts_heard | +0.139 [+0.000, +0.306] (n=36, +5/−1) |
| ecapa_enrollment | +0.039 [+0.029, +0.049] (n=36, +32/−4) |

F3 guard (voice kept; reported, not gated): paired lower bound +0.028 (bar -0.03), clips of member_k_zeroshot under 0.5: 0. Holds.

