# build/ — how the 425-row gold was made (provenance)

One-off scripts from the original construction. They read intermediates that were not kept (`real_candidates.json`,
`gold_out/`, ...), so treat them as a record of the method, not as a rerunnable pipeline:

| step | script | what it did |
|---|---|---|
| 1 | `build_synth.py` (removed 29 Nov, `docs/archive/README.md`) | 235 synthetic replies + few-shot pool from the 500 handwritten replies (gold by construction) |
| 2 | `fetch_real.py` | sampled real code-mixed text from public HF datasets (text only) |
| 3 | `select_real.py` | picked 190 real replies (length, digit share, source mix) |
| 4 | `check_gold.py`, `check_gold2.py` | validated labels written by annotators (token count, label set) |

The final gold is `../gold/eval_set.jsonl`; `../../from_bench.py` maps the 13-label source onto the shared class set.
