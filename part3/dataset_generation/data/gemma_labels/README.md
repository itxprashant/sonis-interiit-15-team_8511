# gemma_labels

Real code-mixed replies tagged by Gemma 4 31B (13 fact types + PLAIN, and a spoken language hi/en/ta per token): the
first tagger training set (`gemma_v1`); its real text was relabelled for v5 and later (`docs/components/dataset_generation.md`).

```
clean.py            load every source -> fix -> filter -> dedupe -> quota select -> split     -> out/clean/rows.jsonl
sangraha_filter.py  pre-filter Sangraha Tamil parquet shards (run where the shards are)        -> $P3_INPUTS/sangraha_ta.jsonl
tag.py              tag rows through an OpenAI-compatible vLLM server (resumable, shardable)   -> out/tag/tags_*.jsonl
prompt.py           frozen tagging prompt v3e: numbered tokens in, `<index> <TAG> <lang>` lines out (used for the full run: SYSTEM sha1 7547a3a8ac in the tag logs)
prompt_pack.py      several replies per request (--pack N)
build_train.py      merge tag shards, add a per-word confidence mask (p >= 0.99)              -> out/train/gemma_v1.jsonl.gz, stats.md
jobs/*.batch          GPU cluster jobs for clean, tag, build_train
out/                OUTPUT, gitignored
```

## Inputs

- `$DATASETS_GREEN`: cucom, COMI-LINGUA, setu, Tanglish-Corpus-185k, massive, naamapadam, civicdex, bank_sms.
- `$P3_INPUTS`: `sangraha_ta.jsonl` (from `sangraha_filter.py`), `claude_synth.jsonl` (replies rendered from the
  Claude templates; train split only), `PHINC.csv`, `hinglish_top/*.parquet`, `cmu_dog/*.parquet`.

A missing source is skipped with a warning and listed in `stats.md`. Quotas per source are `QUOTA` in `clean.py`.

## Splits

`train`, `dev`, `test_in` (held out from the same sources), `test_b` (SETU + CivicDex, never trained on),
`test_c` (COMI-LINGUA LID test, unfiltered). dev/test rows keep Gemma's labels as they are: they are the scoring key.

## Run (the cluster, from the repo root)

```bash
L=$PWD/dataset_generation/data/gemma_labels/out/logs; mkdir -p $L
submit -o $L/clean.out -e $L/clean.err -v RIME=$PWD,PY=...,DATASETS_GREEN=...,P3_INPUTS=... dataset_generation/data/gemma_labels/jobs/clean.sh
# 6 shards, fp8: about 386k train rows in one pass
submit -o $L/tag_s0.out -e $L/tag_s0.err -l walltime=HH:MM:SS \
     -v RIME=$PWD,VLLM_ENV=...,GEMMA_SNAP=...,SHARD=0/6,TAG=full_s0,QUANT=fp8,SEQS=512 dataset_generation/data/gemma_labels/jobs/tag.sh
submit -o $L/build.out -e $L/build.err -v RIME=$PWD,PY=... dataset_generation/data/gemma_labels/jobs/build_train.sh
```

Smoke test: `-q debug` and `LIMIT=300` on the tag job; `CLEAN_ARGS=--limit 2000` on clean. `GOLD=1 GOLD_ROWS=...`
tags the 425-row gold first as a quality check.

## The `gemma_v1` run

411,498 rows kept: train 386,074, dev 7,638, test_in 7,039, test_b 5,915, test_c 4,832. 3.4% of train words are masked.
Prompt `prompt.py` (sha1 `7547a3a8ac`), fp8, temperature 0, seed 4. The full table is in `stats.md` next to the data.
