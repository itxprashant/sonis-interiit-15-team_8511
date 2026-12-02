# Timing of 20 s clips (laptop CPU, 4 threads, batch 1)

Same script and protocol as `docs/figures/time_models.py` (copy in this folder), but each clip is two of the 10 s Kathbath
clips of the same language joined with 0.1 s of silence (19.8 to 20.9 s, text joined). Raw per-clip seconds are in
`timing_results.csv`, machine state per batch in `timing_load.csv`. Runs: `len20` (all models), `len20b` (Tamil P6 repeated).

| Model (per ~20 s clip) | Median s | Note |
|---|---|---|
| e31_raw | 2.52 | 10 s clip: 1.18 |
| CAM++ + ECAPA (clip plus reference) | 1.44 | 10 s: 0.81 |
| IndicConformer Hindi (Option C) | 1.64 | 10 s: 0.77 |
| P6 Tamil, MMS-1b-all member | 16.5 (run len20) | 10 s: 7.28 |
| P6 Tamil, w2v-BERT member | 19.7 (run len20) | 10 s: 5.14 |
| P6 Tamil, IndicConformer member | 8.4 (both runs) | 10 s: 0.76 |
| P6 Tamil ensemble, sum | about 44.6 | 10 s: 13.17 |

Caveats (read before quoting).
- Tamil P6 grows faster than linearly with clip length (the rival table scales with the number of sounds and with the
  CTC lattice), so 20 s costs 3.4 times the 10 s figure, not 2 times. The IndicConformer member went from 0.76 s to 8.4 s
  in both runs, which supports a real effect and not noise.
- Run `len20` had two stalls (one clip took 4,453 s, apparently the machine sleeping) and a few slow clips; medians are
  used. Run `len20b` was taken under memory pressure (only 667 MB RAM free before the MMS batch, one clip 2,961 s) and is
  slower (MMS 56 s, w2v-BERT 46 s); it is kept as raw data and not used for the table.
- The laptop was shared with other jobs (10 to 20 % foreign CPU in the clean batches).
