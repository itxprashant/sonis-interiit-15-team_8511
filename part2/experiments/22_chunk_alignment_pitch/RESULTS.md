# 22 -- Results (`results/bridge_join_report.md`; 244 clips with >= 2 chunks, 4 dev-set voices per sentence)

| measure (lower = more consistent) | 1 as generated | 2 smooth join | 3 + level + timbre | 4 + pitch |
|---|---|---|---|---|
| F0 spread between chunks (cents) | 31.88 | 31.88 | 31.05 | 12.09 |
| loudness spread (dB) | 0.53 | 0.53 | 0.00 | 0.00 |
| timbre spread (dB) | 1.69 | 1.69 | 1.02 | 1.12 |
| gap floor (dB; -180 = digital silence) | -180.00 | -62.16 | -62.56 | -62.78 |
| clip length (s) | 21.95 | 21.50 | 21.50 | 21.50 |

Decision: variant 3's alignment (level + timbre) is in the final pipeline, combined with smooth join v4 (folder 21);
variant 4's pitch shift was rejected after listening (phase artefacts).
