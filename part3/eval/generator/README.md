# eval/generator

Builds the Gemma sets of the Part 3 eval set (`main`, `balance`, `devr`, `extra`): Hinglish / Tamil-English agent replies with accepted readings, written and annotated by
Gemma 4 31B (vLLM on the cluster). Strategy, slices, traps, diversity and splits: [`PLAN.md`](PLAN.md); the scarce-class slice:
[`BALANCE_PLAN.md`](BALANCE_PLAN.md); dev-R: [`DEVR_PLAN.md`](DEVR_PLAN.md). Cleaning, review and splits are in `eval/curation/` (`docs/components/eval.md`).

```
const.py           sizes, quotas, split shares, seed 4, paths (env: EVAL_SET_OUT, EVAL_SET_OVERSAMPLE, GEMMA_V1, TAG_PROMPT, VLLM_URL, MODEL)
samplers.py        fact samplers in real Indian formats; held-out names
traps.py           28 hard cases (our own catalogue)
abbreviations.py   112 rare-but-valid abbreviations (hi-en, ta-en, Tamil script)
rare.py            surfaces for the scarce classes + 14 hard cases (balance slice)
extra.py           the test-only `extra` slice: English-only replies and thin classes (env: EXTRA_ENGLISH, EXTRA_THIN, EXTRA_YIELD)
contrasts.py       dev-R catalogue: surfaces whose reading depends on context, as meanings and pairings
devr.py            dev-R briefs, splits and gold checks (env: DEVR_PAIRS, DEVR_DENSE, DEVR_CORE); devr_freeze.py writes eval/data/devr/
readings.py        code checks of a reading against the gold value (dev-R gate G4b): reading_problem, settle, settle_row
select_seeds.py    real + legacy seed rows; style-reference pool for WRITE (never in the set)
briefs.py          grid / trap / abbr briefs with speech act + opening variety;  balance.py: deficit-driven briefs for the scarce classes
prompts.py         WRITE (+2 seed examples, 3 style refs), NORMALISE (+2 seed examples), FIX, CHECK
llm.py             stdlib vLLM client with a response cache; Fake backend for dry runs
validate.py        gold checks: fill (WRITE placeholders), check_gold (NORMALISE answer), base_kind (-> 14 classes)
values.py          does a reading say the gold value: heard_matches, parts_match, policy_violation, expand_id
run.py             stages: prepare write vet assemble tag normalise check export | all   (--set main|balance|devr|extra; vet is devr only)
```
Jobs: `eval/jobs/build.sh` (serve Gemma + run), `shared/jobs/sync.sh` (rsync + submit), `shared/jobs/serve_vllm.py` (flash_attn workaround).
Output goes to `eval/out/` locally (gitignored) and `$W/eval_set_out` on the cluster; the frozen builds are `eval/data/raw/` and `raw_balance/`.

```bash
python -m eval.generator.run all --fake --limit 2    # dry run, no GPU (shape test only; the output is not data)
pytest eval/tests/test_generator.py                  # offline tests incl. a full fake run
shared/jobs/sync.sh smoke                            # cluster debug queue, LIMIT=2;  full | balance-smoke | balance-full (devr and extra: submit -v SET=..., header of eval/jobs/build.sh)
```
