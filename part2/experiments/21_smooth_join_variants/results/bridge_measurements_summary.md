# Measurements of the plain bridge joins (a team member's analysis, aggregates only)

Source: `code/measure_joins.py`, `code/measure_loudness_jumps.py` on the bridged combined listening set (frozen recipe,
pauses 0.25 / 0.15 / 0.075 s, plain digital-silence joins). Per-voice and per-file tables omitted (dataset speaker ids).

## Gap at each break (s), 376 multi-chunk clips, 436 breaks
| kind | n | pause inserted | exact-zero run (median) | audible gap (median) | audible gap p10 / p90 |
|---|---|---|---|---|---|
| major (full stop) | 228 | 0.250 | 0.45 | 0.55 | 0.49 / 0.66 |
| minor (comma) | 144 | 0.150 | 0.35 | 0.44 | 0.39 / 0.54 |
| word | 64 | 0.075 | 0.28 | 0.38 | 0.31 / 0.52 |

## Chunk length vs the bridge's estimate (812 chunks)
actual > 10 s: 341 (42 %); > 15 s: 93; max 32.2 s; actual / estimate median 1.35 (p10-p90 1.03-2.24); chunks with digits
1.63, without 1.31.

## Loudness spread between chunks of one clip
median 0.77 dB, p90 2.28 dB, max 8.52 dB; 18 of 376 clips > 3 dB.

## Loudness jump across a break (mean power of the last / first 1 s of speech, after - before)
| site | n | median dB | mean abs dB | share abs > 3 dB | share abs > 6 dB |
|---|---|---|---|---|---|
| bridge, major | 228 | 2.00 | 3.40 | 0.45 | 0.14 |
| bridge, minor | 144 | 1.98 | 3.54 | 0.46 | 0.15 |
| bridge, word | 64 | 2.79 | 3.14 | 0.47 | 0.11 |
| model's own pauses (baseline) | 2363 | 0.91 | 2.24 | 0.27 | 0.04 |

## Background floor
The model's own silence floor: median -54.3 dBFS (p10-p90 -71.1 to -50.2), 37.6 dB below speech; the bridge's inserted
silence is exact digital zero, heard as a dropout.
