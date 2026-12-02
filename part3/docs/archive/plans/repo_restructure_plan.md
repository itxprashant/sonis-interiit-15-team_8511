# Repo restructure plan

Status: **approved 2026-11-05; executing on `member_a/restructure`.**

## 1. Goal

Every top-level folder follows one pattern, the current work is separated from past work, and removed code is findable from docs.

```
<component>/
  <code packages>     current code only
  data/               this component's datasets and the scripts that build them (if it has any)
  tests/
  experiments/        past and one-off work for this component (README first; frozen once done)
  README.md           what it is, how to run it
```

## 2. Today (survey)

| folder | py lines | what is in it |
|---|---|---|
| `shared/` | 834 | classes, paths, rng, preprocess, lid |
| `tagger/` | 1,514 | MuRIL inference, rule chunker, LLM-tagger runners for the 425 gold |
| `normaliser/` | 12,106 | both frontends' reading logic (`p3lib` = regex, `wfst`), transliteration, fallback (`escalate`), tables |
| `frontend_pipeline/` | 9,495 | the regex composition (`adapter`, `pipeline`) and 7 benchmarks + 4 eval datasets |
| `eval_set/` | 4,016 | generator, gold checks, cleaner, review page, the current dataset |
| `dataset_generation/` | 7,068 | training data: harvest, synthetic, gemma labels, token gold (pool 9.1 GB, ignored) |
| `experiments/` | 9,296 | 12 one-offs for different components, LOGBOOK |

### The two frontends

| | WFST | regex |
|---|---|---|
| reading logic | `normaliser/wfst/` (18 modules, pynini) | `normaliser/p3lib/layers/` (6 layers exec'd into one namespace) |
| composition | `frontend_pipeline/eval/eval_v2/wfst_frontend.py`: inside an old benchmark | `frontend_pipeline/adapter.py`, `pipeline.py` |
| transliteration | passed in as a function | passed in as a function |
| **self-contained?** | **No.** `numbers.py`, `numwords.py`, `dates.py` load p3lib at runtime for number words, Tamil morphology and month names. Also needs `normaliser/data/tables`, `normaliser.lexicon`, `shared` | **No.** Needs `short_forms`, and `Frontend` also wires the tagger and fallback. p3lib also holds things that are not the renderer: `score.py`, the markup parser, slot samplers, name pools |

So the WFST frontend cannot run without the regex library, and the regex library contains the scorer used to judge both.

Shared by both today: `indicxlit.py`, `xlit_rerank.py`, `short_forms.py`, `lexicon.py`, `data/`, the tagger label format.

### Rule violations found

| where | problem | fix |
|---|---|---|
| `shared/rng.py:8` | `shared` imports `dataset_generation` (`HARVEST_SEED`) | seed constant moves to `shared/rng.py`; harvest imports it |
| `frontend_pipeline/eval/spans/coverage.py:17` | a component imports `experiments` | goes away: `spans` moves into experiments |
| `normaliser/tests/test_escalate.py:85` | normaliser test imports `frontend_pipeline` | goes away: one package |
| `dataset_generation/tests/test_harvest.py:5` | imports `frontend_pipeline.data.scorer_val` | seed comes from `shared` |
| `frontend_pipeline -> eval_set` (holy) | scorer borrows generator helpers | goes away: one package, `eval/scoring/` |
| `serve_vllm.py` | two copies | one, in `shared/jobs/` |

## 3. Target layout

```
shared/                   classes, paths, rng, preprocess, lid; jobs/ (serve_vllm.py, cluster sync)
tagger/
  muril.py  rule_chunker.py
  data/token_gold_425/    the tagger's gold (from dataset_generation)
  tests/
  experiments/            tagger_bakeoff, tagger_prompt_probe, tagger_heads_ablation, gold_425_runners (was tagger/eval)
frontend/
  common/                 transliteration (indicxlit, xlit_rerank), short_forms, lexicon, numerals (new), labels (runs, prepare), data/tables
  wfst/                   grammars, api, fallback spelling, pipeline.py (was wfst_frontend.py), tests/
  regex_based/            layers/, adapter.py, pipeline.py, tests/ (+ fixture handwritten_eval)
  fallback/               normaliser/escalate
  tests/
  experiments/            fact_inventory, grammar_spike_money, wfst_grammar_run, wfst_grammar_iter, wfst_vs_bert_rerank,
                          rule_audit, frontend_train_e2e, span_coverage (was eval/spans), escalation (was eval/escalation)
eval/
  generator/              prompts, briefs, samplers, traps, abbreviations, rare, balance, select_seeds, llm, run, validate, values
  curation/               clean.py, export.py, review.html
  handwritten/
  scoring/                text.py, p3bridge.py, value scorer (was p3lib/score.py), verdicts
  runner/                 the holy bench: config, store, data, prep, frontends, audio, score, report, bench
  data/                   raw, raw_balance, clean, handwritten, reviews
  jobs/                   build.sh, holy.sh, run.sh
  tests/
  experiments/            midterm_eval_attack
  README.md  RUNBOOK.md
dataset_generation/       training data only: data/{harvest,synthetic,gemma_labels,tagging_pool}, tests/, experiments/ (synth_writer_bakeoff)
docs/                     LOGBOOK.md (from experiments/), archive.md (new), per-component maps, plans/, research/, reference/, reports/
```

The top-level `experiments/` goes away, and so does `frontend_pipeline/`.

Import direction: `shared` ← `tagger`, `frontend`, `dataset_generation` ← `eval`. `frontend` may import `tagger` (the pipeline runs
it). No component imports an `experiments/` folder. `dataset_generation` keeps using the p3 markup and samplers from `frontend.regex_based`.

### Making the frontends self-contained

- New `frontend/common/numerals.py` holds the number words, Tamil hundreds and forms, and month names. The regex layers and the WFST
  grammars both import it, so `frontend.wfst` no longer imports `frontend.regex_based` at runtime. WFST tests may still compare to regex.
- `frontend/common/labels.py` holds the V2 label helpers now repeated in `wfst_frontend.runs`, `holy/data.label_runs` and the adapter.
- One entry point each: `frontend.wfst.pipeline.render(...)`, `frontend.regex_based.pipeline.render(...)`, same arguments. The runner's
  frontend classes become thin wrappers, and the coming fallback plugs in the same way.
- Scorer leaves the frontend: `p3lib/score.py` moves to `eval/scoring/`. It is exec'd into the p3lib namespace today, so it
  gets a loader that takes the regex namespace from outside (the scorer may read from the frontend, not the reverse).

## 4. What is removed

Removed code stays reachable: an annotated tag `pre-restructure` on the last commit before the moves, and `docs/archive.md` lists each
item with path, tag and commit, what it did, its main result, and why it went.

| item | replaced by | notes |
|---|---|---|
| `eval/eval_v2/` + `data/eval_v2/` (incl. 5 MB results) | the holy bench | `wfst_frontend.py` is promoted first. Key tables from `results_v1/REPORT.md` go into the archive |
| `eval/audio_bench/` | the holy bench | SageMaker-era; 312 KB |
| `eval/text_e2e/` | the holy bench | 77 lines; `test_pipeline.py` loses its oracle test, ported to the runner |
| `eval/scorer/` + `data/scorer_val/` (35 MB) + `recreate_scorer_val.sh` | the holy bench | **decision D2.** Three dependencies to cut: harvest's leak filter (`_scorer_hashes` reads `val.jsonl`), `shared.semiotic.scorer_bucket`, the bake-off's `L1Counts`. `appendix_c.txt` and the sarvam prompt helpers move to `eval/runner/` |
| `data/enroll/hi_enroll.wav` | `eval/runner/ref_voices/` | a different, Hindi-only voice used only by the old scorer; the bench clones the FLEURS `ref_hi` / `ref_ta` clips, now in the repo |
| `tools/omnivoice/` | **kept**, moves to `eval/runner/tools/omnivoice/` | setup script and requirements for a local OmniVoice environment, plus the standalone TTS CLI (17 KB) |
| `normaliser/xlit.py` | IndicXlit | no live code uses it; drop the `xlit=True` path in p3lib |
| `AGENTS` pointers to `handwritten_eval` as data | fixture only | the files stay in `frontend/regex_based/tests/` since regex golden tests read them |

Experiments are frozen, not maintained. Their imports get the mechanical rename; where a target is deleted the experiment stays as a record
and its README names the tag to run it from. Their tests are dropped from `testpaths` if they cannot run.

## 5. Risks

| risk | handling |
|---|---|
| **`member_b/renderer-redteam` is active**: 2 commits, new `layer7_redteam.py`, 125 lines changed in `adapter.py` | Merge it before the move (D1). Otherwise Member B rebases across every rename. Note it changes regex scores |
| Package named `eval` shadows the builtin only if someone writes `import eval` | Always `from eval.x import y`; no bare import. Add to `AGENTS.md` |
| Layered exec in p3lib: moving names can change shadowing | Golden gate below; `numerals.py` extraction is its own commit |
| Grammar output changes when tables move | Golden gate below |
| The cluster paths: `sync.sh` excludes, batch scripts, `.synced_sha` | Updated in the same commit; debug smoke at the end |
| Other sessions commit to this branch | Work on `member_a/restructure`, one phase per commit, rebase before each phase |
| 300+ doc references | Mechanical rename, then a grep gate. `LOGBOOK.md` and `docs/reports/` are history and are not rewritten |

## 6. Execution

Before starting: job `152557` finished, output frozen in `eval_set/data/raw_balance/`, audit patches applied, `clean` rebuilt, all
committed. The audit runs first because it calls `python -m eval_set.clean` and writes to the old paths.

**Gates after every phase:**
1. `pytest` passes as before (948 of 949 at the merge; the one failure needs gitignored data), minus tests deliberately removed.
2. **Golden outputs byte-identical.** Before phase 1, snapshot `run regex decode` and `run wfst decode` on all of `clean` (identity
   transliteration, CPU) plus `python -m eval_set.clean`. Each phase must reproduce the same texts and the same `final.jsonl`.
3. No forbidden imports (an AST check, added as a test in phase 1).

| phase | work | commit |
|---|---|---|
| 0 | Tag `pre-restructure`; branch; golden snapshot; merge `renderer-redteam` if D1 says so, then re-snapshot | |
| 1 | Fix the rule violations; add the import-direction test | "Fix import direction" |
| 2 | `git mv` `eval_set` → `eval/` (generator, curation, scoring, handwritten, data, jobs); `frontend_pipeline/eval/holy` → `eval/runner`; update imports, `shared/paths.py`, `pyproject.toml`, `.gitignore`, batch, `sync.sh` | "Top-level eval" |
| 3 | `normaliser` + composition → `frontend/{common,wfst,regex,fallback}`; `wfst_frontend.py` → `frontend/wfst/pipeline.py`; `tagger/data` | "Top-level frontend" |
| 4 | Extract `numerals.py` and `labels.py`; move the scorer out of p3lib; WFST no longer imports regex | "Self-contained frontends" |
| 5 | Move experiments into owners; `LOGBOOK.md` → `docs/` | "Experiments live with their component" |
| 6 | Delete section 4 items; write `docs/archive.md` | "Remove superseded evals" |
| 7 | Docs: `AGENTS.md`, `README.md`, `docs/architecture.md`, `docs/maintaining.md`, per-component maps, component READMEs. Grep gate: no `frontend_pipeline`, `normaliser/`, `eval_set`, `eval_v2` outside history files | "Docs follow the new layout" |
| 8 | `pip install -e .` in a fresh venv; FAKE bench; the cluster debug smoke of the runner and generator | |

About 3 to 5 hours of work, no GPU beyond the final smoke. `main` is updated only when you say so.

## 7. Decisions (made 2026-11-05)

- **D1:** merge `member_b/renderer-redteam` before moving.
- **D2:** only the current scorer stays: `eval/scorer` and `scorer_val` are removed. A small hash list keeps harvest's leak filter working.
- **D3:** `dataset_generation/` stays separate for training data; only `token_gold_425` moves, to `tagger/data/`.
- **D4:** `frontend/fallback/` holds `normaliser/escalate`.
- **D5:** the bench lives in `eval/runner/`. The regex frontend is `frontend/regex_based/` (`regex` would collide with the PyPI package).
