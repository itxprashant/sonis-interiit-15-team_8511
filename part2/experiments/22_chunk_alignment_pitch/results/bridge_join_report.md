# Bridge joins and chunk-to-chunk voice consistency (current final system, chunked clips)

244 clips with >= 2 chunks (of 244; breaks not located: 0), normalised text, 4 dev-set voices per sentence. Lower spread = chunks sound more like one voice. Gap floor = level of the quietest 10 ms inside the pauses (-180 dB = digital silence, the audible dropout).

| measure | 1 current | 2 smooth join | 3 + level + timbre | 4 + pitch |
|---|---|---|---|---|
| F0 spread between chunks (cents) | 31.88 | 31.88 | 31.05 | 12.09 |
| loudness spread (dB) | 0.53 | 0.53 | 0.00 | 0.00 |
| timbre spread (dB) | 1.69 | 1.69 | 1.02 | 1.12 |
| gap floor (dB) | -180.00 | -62.16 | -62.56 | -62.78 |
| clip length (s) | 21.95 | 21.50 | 21.50 | 21.50 |

Per-chunk F0 histograms, spectra and loudness before / after: plots/ in the listening folder.
