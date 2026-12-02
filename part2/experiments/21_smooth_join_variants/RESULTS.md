# 21 -- Results

Numbers from the project log and the archived listening-folder notes (v1-v5) and from the measurement summaries in
`results/`. No human listening test beyond the team's own listening; all measures are signal measures.

| version | speech cut? | heard gap vs target | decision |
|---|---|---|---|
| plain bridge (no join) | none | full stop 0.55 s vs 0.25 s; comma 0.44 vs 0.15; word 0.38 vs 0.075 (medians, 436 breaks); digital-silence dropout at every break | replaced |
| v1 amplitude trim | no (max cut frame <= -50 dB) | 0.52 s vs 0.20 s target (mean non-speech 0.31 s kept after the last word) | rejected |
| v2 word cut | yes, 20-35 % of chunks (up to +7.8 dB re speech) | -- | rejected |
| v3 word cut + -30 dB guard | no (0 of ~2,000 chunks) | full stop median 0.250 s (94-99 % on target); comma 0.150 s; word 0.12-0.19 s | superseded by v4 |
| **v4 words UNION VAD** | -- (not separately measured) | -- | **final** (listening) |
| v5 VAD only | -- | gaps returned (listening) | rejected |

Prototype (`results/reassemble_prototype_summary.md`, 376 clips, 436 breaks): dropout share 0.828 (original) -> 0.000 with
room tone; |jump| > 3 dB at the 1 s window 33 % -> 11 % with level smoothing.
