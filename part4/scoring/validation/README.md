# Reference outputs of the frozen Part 4 system and its baselines

Scores of the frozen system and of the three baselines on all 300 clips of `PART_FOUR_DATASET/inputs/manifest.csv`
(development data: 5 sources × Hindi/Tamil × 30 clips, 115 minimal-pair rows).
`pronunciation/validation/evaluator_partfour_scores.csv` comes from a different configuration (E52 naturalness, another
speaker-similarity scale and pronunciation scorer) and is not a reference for this code.
`PART_FOUR_DATASET/` is our team's mid-term Part 4 test set (the `part4/` folder of the mid-term `test_set.zip`; its
`inputs/manifest.csv` has SHA-256 `a47409156cd825e546706ec99d2876bb33cb382e910d0e8e48ecdadc235a9bcf`). It is not in code.zip: unpack that set as `PART_FOUR_DATASET/` to
re-run this.

| File | What |
|---|---|
| `partfour_system_scores.csv` | `system/part4_scores.csv`: `clip_id,criterion,score,predicted_word`, 900 rows |
| `partfour_baseline_scores.csv` | `baseline/part4_baseline_scores.csv`: same columns, UTMOS22 / WavLM-SV / IndicConformer GOP |
| `partfour_system_run_info.json`, `partfour_baseline_run_info.json` | the runs' `run_info.json`: commit, versions, pinned checkpoints, seed, command, hashes |

## How they were made

One command, from commit `54cbe64` (exported with `git archive`, so the commit is given with `P4_CODE_COMMIT`), offline,
CPU only (one 16-core cluster node, no GPU), 2026-12-02:

```bash
python -m scoring.make_part4_outputs --input_manifest PART_FOUR_DATASET/inputs/manifest.csv --seed 0 \
    --output_dir <out>/part4 --zip <out>/outputs.zip --no_lock --pron_python <Python 3.11 env>
```

- System 2,327 s, baselines 1,182 s (59 min in all). Both CSVs pass `scoring/check_part4_output.py`; 0 fallback rows in
  either (`neutral_fallback_counts` in both run_info files).
- SHA-256: manifest `a4740915…9bcf`, system CSV `114b1ede…e48f`, baseline CSV `c980776d…d083`; the resulting
  `outputs.zip` (14 files) `58b44360…9ef3`.
- The tokenizer caches (`pronunciation/.cache/tok/`, `baselines/.cache/tok/`) must be filled first on an offline machine
  (`tools/prefetch_models.py`): without them the baseline's pronunciation gets the neutral fallback on every clip and
  the run stops (the all-neutral check), as a first attempt of this run did.

## Checks

- The Hindi pronunciation scores (`ranker_rescaled`, `pronunciation/ranker.py`; README §3.3) run from 0.655 to 0.934
  (median 0.852): all 150 clips are in the "readable speech" band (>= 0.56).
- A second run of the same commit on the same node gave a byte-identical system CSV.
- With `--aggregate worst1`, the Hindi pronunciation scores equal `pronunciation/validation/optionC_partfour_scores.csv`
  within 4e-6, every `predicted_word` equal; naturalness, speaker similarity and Tamil P6 do not depend on the Hindi
  clip score.
- A separate run of the system on the 12 clips of `scoring/dev_manifest.csv` was identical on naturalness and
  speaker similarity, and on pronunciation except one Tamil clip that differed by 1e-6: the Tamil P6 models are not
  bit-for-bit deterministic between runs (differences of 1e-6 to 5e-6, also seen in `docs/final_verification.md`).
  So compare re-runs with a tolerance, not byte for byte.
