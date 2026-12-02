# rime: a text frontend for voice agents (Part 3)

Part 3 turns the raw text of a voice agent (Hinglish or Tamil-English: amounts, dates, phone numbers, IDs, names, units) into the
spoken form a TTS can read. A tagger marks each span with its class and reading language; a rule-based span renderer writes the spoken text.

```
shared/              class set, seeded RNG, paths, preprocess, job helpers
dataset_generation/  training-data builders (the lineage of the final training set)
tagger/              the final tagger (v7.py), the rules-only control (rule_tagger.py), the CRF head
frontend/            renderer/ (span renderer + rule book), planner/, common/, data/, fallback/, bridge/ (the older OmniVoice voice path), settings.py (the RIME_* switches)
eval/                runner/ (the benchmark), scoring/, curation/, generator/, handwritten/, data/, jobs/, release/, experiments/ (the eval studies)
spelling_ranker/     the shipped spelling ranker's frequency table (freq_large/data/, read at run time with weights/spell_freq) + research code (head.py's HeadRanker is not in the runtime)
docs/                the experiment index, results, research notes, reports, plans, the LOGBOOK of every run, superseded docs
```

Final system: the input sanitizer, the final_v7 tagger (a LoRA adapter on a frozen MuRIL-large, `tagger/v7.py`), the P1 planner and
short-form meanings (two LoRA adapters on the same MuRIL-large), the frequency spelling ranker (`weights/spell_freq`, `RIME_XLIT=freq`) with its
E4B word fallback, fallback retrieval, the span renderer and the Gemma 4 E4B fallback for spans no rule parses, composed by `build_frontend` in `frontend/renderer/pipeline.py`;
Part 2's final system speaks the text. Weights and their SHA-256 hashes: [eval/release/weights.md](eval/release/weights.md).

## Setup

Python 3.13 for the pinned environments (`requirements/part3-eval.txt`, `part3-train.txt`; the package itself needs 3.11 or newer);
the baseline's vLLM server has its own Python 3.10 environment (`requirements/part3-vllm.txt`).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements/part3-eval.txt   # pinned (part3-vllm.txt: the baseline server; part3-train.txt: training)
pip install -e ".[dev]"
```

Models: the trained weights (the tagger `weights/tagger_lora_large/`, a LoRA adapter on the shared MuRIL-large `weights/muril-large-cased/`;
the short-form reader `weights/sense_lora_large_2/`; the spelling ranker `weights/spell_freq/`; the earlier models,
[eval/release/weights.md](eval/release/weights.md)) come with code.zip's `fetch_large_files.py`; the public ones (MuRIL base, IndicXlit,
Gemma 4 E4B; Sarvam-M with `--with-baseline`) at their pinned revisions, every file's SHA-256 checked:

```bash
python -m eval.release.download_models --dest models --env-out cluster.env   # --check: verify only
```

Extras in `pyproject.toml`: `dev` (everything the tests need), `eval` (benchmark runner), `frontend` (rapidfuzz, numpy, starlark), `jobs` and `tag-gpu` (GPU stacks; add a CUDA torch wheel), `retrieval`, `diversity`, `harvest`, `ingest`, `mix`.

## What you can run

One command, no models and no GPU (the FAKE bench: gold tags, identity transliteration, echo baseline). It runs every text stage on
2 replies per pair and slice and writes `REPORT.md`:

```bash
export FAKE=1 N_ITEMS=2 OUT_DIR=/tmp/rime_smoke
for s in "items" "tag" "xlit decode" "xlit e2e" "run spans decode" "run spans e2e" "run baseline e2e" "score"; do
  python -m eval.runner.bench $s
done
```

| Goal | Command |
|---|---|
| the headline benchmark on a GPU cluster | `eval/jobs/run.sh smoke`, then `eval/jobs/run.sh full` ([eval/RUNBOOK.md](eval/RUNBOOK.md); copy `cluster.env.example` to `cluster.env` first; works from a git checkout or an unpacked `code.zip`). Its `tts` stage speaks through Part 2's submitted inference by default (`TTS_VOICE=part2_frozen`, the voice of the end-term outputs: `P2_REPO`, default `part2/` beside `part3/` as code.zip lays them out); the speakers are Part 2's dev enrollees when `P2C` (Part 2's development folder, not part of this submission) is set, else the shipped reference voices `eval/runner/ref_voices/` (one per language; heard numbers then differ from the reported ones). Without Part 2: `VARS="TTS_VOICE=omnivoice"` (base OmniVoice) or stop before `tts` (`VARS="STAGES=..."`). `TTS_VOICE=part2` needs Part 2's development folder (`P2C`, `P2_PY`, `P2_W`), which is not shipped |
| the benchmark's stages one by one | `python -m eval.runner.bench <stage>` ([eval/runner/README.md](eval/runner/README.md)) |
| the end-term outputs (ours and the baseline, spoken by Part 2's submitted inference) | `submit -P <project> -o <log> -e <log> -v INPUTS=<released folder>,SEED=...,EXCLUDE_TEAM=...,SPEAKERS=...,SPEAKER_ID=...,PROMPT_DIR=...,OUT=...,CODE_COMMIT=... eval/jobs/generate.sh` (the `# scheduler directive` project and log lines are placeholders); without batch: `JOB_WORKDIR=$PWD INPUTS=... SEED=... ... bash eval/jobs/generate.sh` (section "generate" in [eval/runner/README.md](eval/runner/README.md)) |
| the benchmark's text stages on one GPU machine without batch | the loop above without `FAKE=1`, with `TAGGER_DIR`, `ENCODER`, `XLIT_DIR`, `MLM`, `FB_LLM` set and a Sarvam-M server at `LLM_URL` for the baseline (section "Environment" in [eval/runner/README.md](eval/runner/README.md)) |
| the span renderer's rule book and examples | `pytest frontend/renderer/tests` |
| rebuild the clean eval set | `python -m eval.curation.clean` |
| build this part's `code.zip` subset from a commit | `python -m eval.release.build_code_zip --ref <commit>` (the frozen one: the commit the team `freeze.txt` names on its `part3/` line; default `HEAD`) |

Benchmark systems (`eval/runner/systems.py`): `tagger`, `spans@decode|e2e|oracle` (the final system), `baseline@e2e|oracle` (the prompted-LLM baseline), `rules@e2e` (rules-only control), `spans_noplan` and `baseline_clean` (ablation and extra rows), `raw`, `oracle`.

## Where things are

- **Weights and hashes:** [eval/release/weights.md](eval/release/weights.md).
- **Licences and attribution:** [NOTICE](NOTICE) (with `LICENSES/`) and the data manifest [docs/release/data_manifest_part3.csv](docs/release/data_manifest_part3.csv).
- **Frozen prompts:** the Appendix C baseline prompt is `eval/runner/appendix_c.txt` (its request is pinned by `eval/tests/test_baseline_request.py`); the fallback prompt is `frontend/fallback/prompt.py`; the training-data labelling prompts are `dataset_generation/data/{tagging_v5,final_v7}/prompt.py`.
- **Selection and bootstrap (Appendix A):** `eval/scoring/appendix_a.py` (`select` picks the 25 replies per pair, `ci` / `paired_ci` give the confidence intervals); `eval.runner.generate` uses `select` for the end-term outputs, `eval/runner/report.py` and `results_csv.py` use the intervals.
- **Scoring:** `eval/runner/score.py` (verdicts and row tables), `eval/scoring/cer.py` (CER), `eval/scoring/ps_tools.py` (the organisers' scoring tools). Our own eval split: `eval/curation/` and `eval/data/clean/splits.json`.
- **Seeds and data order:** seed 4 everywhere through `shared.rng.rng_for`; the final tagger's runs (seeds 4, 5, 6): `tagger/experiments/final_v7/`.
- **Determinism:** both text paths are greedy (the Appendix C baseline at temperature 0, seed 0; our fallback reader k = 1 without sampling) and the voice is seeded per reply (`P2_SEED` = 42). The baseline is served by vLLM in bf16 with up to 64 requests batched, so a rerun can, rarely, differ by a token; the locked outputs are the record (`outputs_hash.txt`). Training (tagger, sense readers) is seeded but GPU kernels are not forced deterministic, so a retrain matches up to GPU nondeterminism. The IndicXlit beam rescored by MuRIL ranks text candidates inside the frozen pipeline, deterministically; it never picks between generated outputs.
- **Eval data:** `eval/data/clean` (1,698 rows; `validation` and `test`), `eval/data/devr` (renderer dev set), `eval/data/handwritten`, `eval/data/hard` (26 attack rows written by Claude, never reported), `eval/data/labels_v7*` (the v7 gold overlays, `GOLD=v7`) ([eval/data/README.md](eval/data/README.md)).

## Research and experiments

Everything tried on the way to the final system is here, including the arms that lost; nothing outside the shipped path is a default.

- **Index of every experiment:** [docs/experiments.md](docs/experiments.md): one row per folder (`eval/experiments/`, `frontend/experiments/`,
  `tagger/experiments/`, `dataset_generation/experiments/`) with its question and what became of it. Each folder's README gives the
  question, how to run it, the result and the decision.
- **Results that describe the system:** [docs/results.md](docs/results.md), each with its set and its LOGBOOK entry.
- **The ledger of every run:** [docs/LOGBOOK.md](docs/LOGBOOK.md) (newest first: job ids, seeds, commits, numbers, decisions).
- **Reports:** `docs/reports/`: the end-term runs (`endterm_runs/`), the system's architecture (`part3_architecture/`), the pipeline's
  history (`pipeline_history/`), the tagger (`tagger_report/`, the v5 sprint, v6 attributes, the final tagger's problems), prosody and the
  audio delivery study, the PS compliance audit (`v5_merge_and_ps_audit.md`).
- **Research notes:** `docs/research/` (input robustness, the PS optional directions, written form in the voice, the questionnaire pipeline
  and its rule-book bridge, prosody handoff, the pronunciation editor, a literature survey) and the plans they followed, `docs/plans/`.
- **Research packages:** `spelling_ranker/`, `frontend/{retrieval,editor,questionnaire}`, the language-generation
  pipeline (`eval/experiments/questionnaire/langgen/`: rule books for new languages from model answers, Bhojpuri among them).
- **Earlier systems:** `docs/archive/` (the mid-term system and report, the WFST and regex frontends, old plans; its README maps old paths)
  and the commit each removed component can be run from.
- **Training data:** `dataset_generation/` builds every set the taggers were trained on; provenance per step in
  `dataset_generation/data/final_v7/MANIFEST.md` and `docs/release/data_manifest_part3.{md,csv}`.

The organisers' problem statement and guidelines (`docs/reference/` in the repository) are not in this archive.

## Tests

```bash
pytest                      # all components
pytest frontend/renderer/tests eval/tests shared/tests tagger/tests
pytest eval/release/tests   # the release tools; the subset's import-closure and banned-term scan (test_scrub.py) is in the repository, not in code.zip
```

## Conventions

Seed **4**. JSONL is written with `ensure_ascii=False, sort_keys=True`. Paths come from `shared/paths.py`. Imports go `shared <- tagger <- frontend <- eval`
(enforced by `shared/tests/test_layering.py`). Bulk data and weights are not in the repository.
