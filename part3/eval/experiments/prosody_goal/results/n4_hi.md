# N4 n4_hi_v1

Exploratory probe, one seed per (reply, voice, arm), no gate and no verdict. Differences are paired per reply, mean [95% bootstrap over replies, 10,000 resamples, seed 4] (+n / -n = replies up / down). A measured effect is not a naturalness claim: the listeners' pack decides.

## N4: B with member_k_pvcmix_hi (prompt as served) against B with member_k_zeroshot (enrollment only)

| voice | clips | pitch span per phrase (st) | energy span per phrase (dB) | facts heard | ECAPA to the enrollment | clips under 0.5 |
|---|---|---|---|---|---|---|
| member_k_pvcmix_hi | 36 | 5.15 | 26.50 | 82/82 | 0.786 | 0 |
| member_k_zeroshot | 36 | 5.45 | 25.58 | 82/82 | 0.846 | 0 |

member_k_zeroshot - member_k_pvcmix_hi, paired per reply (mean [95% bootstrap]):

| measure | difference |
|---|---|
| pitch_span_st | +0.302 [-0.361, +0.947] (n=36, +22/−14) |
| energy_span_db | -0.920 [-1.998, +0.091] (n=36, +14/−22) |
| facts_heard | +0.000 [+0.000, +0.000] (n=36, +0/−0) |
| ecapa_enrollment | +0.060 [+0.048, +0.071] (n=36, +33/−3) |

F3 guard (voice kept; reported, not gated): paired lower bound +0.048 (bar -0.03), clips of member_k_zeroshot under 0.5: 0. Holds.

