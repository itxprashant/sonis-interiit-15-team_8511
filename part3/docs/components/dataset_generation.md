# Dataset generation

## Current vs obsolete (read first)

**Current.** The final tagger (final_v7 `B_s4`) trained on `train_v7`, built by `data/final_v7/` (README and MANIFEST there; prompts v7a / v7b / v7c, schema `docs/components/tags_v7.md`). The rows below are the 14-type class set and the `gemma_v1` pipeline (v3e), which feed it as stored rows. Labelling before v7 used prompt v5a (16 tags, `data/tagging_v5/`, `docs/components/tags_v5.md`; attributes `data/tagging_v6/`, `docs/components/tags_v6.md`); v5 sets are listed under Truth.

| What | Where | Notes |
|---|---|---|
| **Class set**: 14 types + `lang` ∈ hi/en/ta per token | **`docs/components/tags.md`** (the list); `shared/semiotic.py` `TAGGER_CLASSES`. Spelled out with rules in the prompt below | `PLAIN NAME ABBREVIATION LETTERS MONEY MEASURE DATETIME RANGE CARDINAL ORDINAL FRACTION PHONE EMAIL ID` |
| **Labelling prompt v3e** (Gemma 4 31B; superseded by v5a for new data) | `dataset_generation/data/gemma_labels/prompt.py`; same file on the cluster at `workdir/member_b/rime-train/tag/prompt.py` | Numbered tokens in, `<index> <TAG> <lang>` out. Decision order, reading-language rule and 2 worked examples inside. README records sha1 `7547a3a8ac` |
| **Gemma-tagged set `gemma_v1`** (411,498 rows) | the cluster `workdir/member_b/rime-train/out/train/gemma_v1.jsonl.gz` (+ `stats.md`); pipeline code in `dataset_generation/data/gemma_labels/`; its train split holds 30,409 Claude-written `claude_synth*` rows (drop them in every loader) | Splits: train 386,074 · dev 7,638 · `test_in` 7,039 (same sources, held out) · `test_b` 5,915 (SETU + CivicDex, never trained on) · `test_c` 4,832 (COMI-LINGUA LID test). Row: `{id, source, pair, split, tokens, tags, langs, mask}`. `mask=0` on words Gemma was unsure of (p < 0.99, 3.4 % of train). fp8, temperature 0, seed 4 |
| Tagger trained on it (V2, CRF; discontinued, **must not ship**: it saw the Claude rows) | the cluster `workdir/member_b/rime-train/out/models/v1/models/V2_s1234/`; `SUMMARY.md` and preds next to it | scores: `docs/LOGBOOK.md` entry of 2026-11-02 |
| Cleaned inputs before tagging | the cluster `workdir/member_b/rime-train/out/clean/rows.jsonl` (+ `stats.md`, `samples.md`), `out/clean_extra/`, raw shards `out/tag/tags_full_s{0..5}.jsonl`, `tags_extra.jsonl` | Sources: `workdir/datasets_green/` + `workdir/member_b/inputs/` (PHINC, Hinglish-TOP, CMU-DoG, Sangraha-ta, `claude_synth.jsonl` (train only), `gold_rows.jsonl` = the 425 gold texts) |
| 425-row token gold | `tagger/data/token_gold_425/` (`docs/components/tagger.md`) | The human-checked tag gold; its 13-label source is mapped to the 14 types + `lang` |
| Labelling prompt v4a (superseded by v5a; never run at scale; removed 29 Nov) | was `tagging_v2/prompt.py` | v3e with the eval set's definitions: a range joined by a word is one RANGE; short dial codes, bare amounts, IDs with year-like groups, station codes named. |

The `member_b/tagger-train` code (`gemma_labels/`) is on `main`. `shared.paths.GEMMA_V1` (`tagging_pool/gemma_v1.jsonl.gz`) and `GEMMA_TRAIN` (`gemma_labels/out/train/gemma_v1.jsonl.gz`) name local copies; only study code reads them (`data/synthetic/v4/{acronyms,english_words}.py`, `eval/experiments/questionnaire/corpus.py`, `eval/experiments/tagger_error_analysis/train_ranges.py`), and the data itself lives on the cluster (above).

**Obsolete.** Do not build on these. They stay only because the renderer still reads them, or as provenance.

| What | Where | Replaced by | Why kept |
|---|---|---|---|
| p3 markup and 31 p3 labels (`{raw\|amt.hi}`, `[english]`, `<Name\|native>`, `B-AMT.hi`, `{{AMOUNT.hi}}` slots) | the old regex renderer's markup (removed 2026-11-29), `synthetic/templates/` | 14 types + `lang` | nothing reads them now: the old regex renderer that consumed them is removed (branch docs/audit @ `b88b2bc`) |
| Writer-chosen reading-language tags (`.hi` / `.en`) | templates, handwritten eval | the reading-language rule in prompt v3e (computed per token) | — |
| **500 "handwritten" replies** | `frontend/common/reading/tests/handwritten_eval/` (+ `EVAL_SPEC.md`) | `gemma_v1` test splits (tagging), and the planned Part 3 test set (`docs/reports/tn_testset_research.md`) | LLM-agent written, old markup. Old results (the WFST + BERT rerank report, audio bench run 1) refer to it |
| Encoding A atoms (bake-off) | tagger_bakeoff experiment (removed 2026-11-29; branch docs/audit @ `b88b2bc`) | windowed `<index> LABEL lang` codec | Bake-off provenance |

Agent map for `dataset_generation/`. Products: the **real tagging pool** (fetched public text), the **Gemma-labelled training set** (real replies tagged by Gemma 4 31B,
the old V2 tagger's data) and the **final_v7 training data** (`data/final_v7/`, the final tagger's). The Claude-written synthetic replies (templates + markup) were removed on 2026-11-29
except two files (below); the old regex renderer that parsed their markup went with them. `data/tagging_v5/` and `data/tagging_v6/` hold the builders of the Gemma-written and relabelled sets of the earlier taggers; the data is built on the cluster and is not in git.

Reader research (opt-in, no default) adds `data/retrieval_research/` (source-preserving extraction, grouped splits, requests for open-model readings; `shared.paths.RETRIEVAL_DATA`) and `data/pronunciation_editor/` (constructed edit pairs; `shared.paths.EDITOR_DATA`). Their READMEs own the details; commands: [research/editor/data_commands.md](../research/editor/data_commands.md).

## Layout

```
dataset_generation/
  data/
    harvest/            fetch -> assemble -> split -> pack -> mix -> audit   (python -m dataset_generation.data.harvest)
    recreate_tagging_pool.sh   pack_tagging_pool.sh        entry points
    tagging_pool/       OUTPUT, gitignored: pool, lid, train/val/test, by_slice, raw, parsed, audit
    synthetic/          what is left of the Claude-written templates: templates_all.jsonl (eval/generator dedupe), v4/acronyms.py + english_words.py + lexicon/acronyms_curated.tsv (frozen rule_audit); the rest was removed 29 Nov
    gemma_labels/       clean.py -> tag.py (Gemma via vLLM) -> build_train.py, jobs/*.batch (cluster); output in dataset_generation/data/gemma_labels/out/
    tagging_v5/         the v5 set: prompt.py (v5a, 16 tags), write.py + targets.py (Gemma writes synthetic replies), rows.py, jobs/gemma.sh
    tagging_v6/         attribute pass: attr.py (Gemma, one enum per span over v5a-labelled rows), targets.py, write.py, jobs/gemma.sh; `docs/components/tags_v6.md`
    final_v7/           the final tagger's training data (relabel by Gemma + Qwen, mine, generate, swaps, gazetteer, name pass, C2 mix): README, MANIFEST (PS §9 provenance), jobs/*.batch, tests/
    pronunciation_editor/  retrieval_research/   reader research data builders (see above and their READMEs)
  tests/                test_harvest, test_from_bench, and the editor / retrieval builders' tests
```

## Truth

| What | Where |
|---|---|
| seed, `KEEP_CELLS`, quotas, paths | `dataset_generation/data/harvest/const.py` (paths come from `shared/paths.py`) |
| RNG | `shared.rng.rng_for`, never `random` |
| sources, download | `harvest/catalog.py`, `sources.py`, `download.py` |
| assemble + coarse pre-tags | `harvest/assemble.py`, `inject.py`, `coarse.py`, `text.py` |
| split 85/5/10 | `harvest/split.py` |
| pack for a slow box, NLLB Tamil island mix | `harvest/pack.py`, `harvest/mix_ta.py` |
| audit CSVs | `python -m dataset_generation.data.harvest audit` -> `tagging_pool/audit/` |
| 425-row gold, 13-label source -> 14 types | `tagger/data/token_gold_425/gold/`, `python -m tagger.data.token_gold_425.from_bench`; label rules `LABEL_GUIDE.md` |
| Gemma training set: sources, quotas, splits | `data/gemma_labels/clean.py` `QUOTA`, `LOADERS`; split names in `data/gemma_labels/README.md` |
| Gemma tagging prompt | `data/gemma_labels/prompt.py` (v3e, 14 tags + hi/en/ta per token; made `gemma_v1`); `tag.py --prompt <path>` takes another prompt file; `data/tagging_v5/prompt.py` (v5a: v4a plus TITLE / SHORT / SCORE, `docs/components/tags_v5.md`); `data/final_v7/prompt.py` (v7a, B_s4's labels), `prompt_v7b.py`, `prompt_v7c.py` (retrain; `docs/components/tags_v7.md`) |
| gemma_v5 data (cluster) | `data/tagging_v5/`: `targets.py` phenomena + confusers (rules ours), `write.py` Gemma 4 31B writes K=5 replies per brief (seed 4, namespace `tagging_v5_synth`), `rows.py synth` dedups and splits by brief; `jobs/gemma.sh` serves Gemma (fp8) and runs `STEPS=write+synthrows+waitrows+label` (`LABEL_SETS=val,v1sub`, `SHARD=i/n`); training files: `tagger/experiments/two_level/build_data.py` |
| confidence mask | `data/gemma_labels/build_train.py` `THRESH = 0.99` |
| final_v7 training data (`train_v7`, 127,947 rows, the final tagger's) | `data/final_v7/`: `lint.py` / `sets.py` (stored rows -> v7), `label.py` + `prompt.py` (Gemma + Qwen, prompt v7a), `reconcile.py` (both models must agree), `mine.py`, `cells.py` + `write.py` + `gates.py` (Gemma-written replies), `fixes.py`, `lang_rule.py`. Endterm retrain additions: `swaps.py`, `gazetteer.py`, `name_pass.py` + `name_merge.py` + `name_swaps.py`, `prompt_v7b.py`, `prompt_v7c.py`, `relabel_fix.py`. Per-step provenance and prompt SHAs: `data/final_v7/MANIFEST.md` |

Decontamination: `harvest/assemble.py` drops any pool row whose text hash is in `harvest/blocked_hashes.txt` (the text hashes of the retired Part 3 scorer val set, `docs/archive/README.md`), so the pool never contains that text.

What is left under `data/synthetic/` was written by Claude agents: development only (the `claude_synth*` rows of `gemma_v1` came from it; never in `train_v7`). `data/tagging_v5/` is written by Gemma. Final training data must come from
open models (PS rule), recorded in the data manifest.

## Regen (seed 4)

```
dataset_generation/data/recreate_tagging_pool.sh     # python -m dataset_generation.data.harvest recreate
```

`recreate` = fetch → assemble `KEEP_CELLS` → split.

`python -m dataset_generation.data.harvest pack` (or `dataset_generation/data/pack_tagging_pool.sh`) fetches only `KEEP_SOURCES`, samples seed 4, writes `dataset_generation/data/tagging_pool/rime-tn-carriers.tar.gz`. `--mix` fills `ta_mix` with NLLB island mix (`dataset_generation/data/harvest/mix_ta.py`, `facebook/nllb-200-distilled-600M`). Unpack: `tar xzf rime-tn-carriers.tar.gz -C data`.

Done when: `dataset_generation/data/tagging_pool/{pool,train,val,test}.jsonl` exist.

