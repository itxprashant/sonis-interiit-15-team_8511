# Architecture

Part 3 asks for a text frontend for voice agents: raw agent text (Hinglish, Tamil-English, amounts, dates, IDs, names) in,
speakable text out, so a TTS reads it right. This repo builds that frontend, the data behind it and the benchmark that judges it.
How a reply goes through the frontend: [part3_overview.md](part3_overview.md). Results: [results.md](results.md).

```
dataset_generation ──► tagger ─────┐
   (training text)     (what is each span, which language)
                                   ├──► eval ──► the benchmark, the eval sets and how they are built
              frontend ────────────┘
   (how a span is spoken: the planner, the span renderer's Starlark rule book, transliteration, fallback)

shared  ◄── imported by all of the above: class set, tag schemas, seeds, paths, job helpers
```

## The five components (and two side folders)

Every one has the same shape. A folder that does not apply is simply absent.

```
<component>/
  <code>          the component's packages
  data/           its datasets and the scripts that build them (small frozen sets tracked, bulk gitignored)
  tests/          unit tests
  experiments/    one-off and past work for this component: frozen once done (docs/experiments.md)
  README.md       what it is, how to run it
```

| Folder (import name) | Owns | Does **not** own |
|---|---|---|
| `shared/` | the class set (`semiotic.py`), the tag schemas (`tags_v6.py`, `tags_v7.py`), `rng_for`, `paths`, preprocessing (digit folding), `jsonl.py`, `llm.py`, `jobs/` (`sync.sh`, `common.sh`, `serve_vllm.py`: cluster sync, shared job blocks, vLLM launcher) | anything with a model, a dataset or a score |
| `dataset_generation/` | training data: the real tagging pool, synthetic replies, open-model labels (`data/final_v7/`: mined real text, generated cells, two models' labels reconciled; `data/tagging_v5/`: the v5 rows) | the eval sets, the tagger |
| `tagger/` | span and language tagging: `v7.py` (final_v7, the tagger: MuRIL with a two-level head; the shipped checkpoint is named in [tagger.md](components/tagger.md)), `export_weights.py`, `crf.py`, `rule_tagger.py` (the rules-only control), `mind.py` (`m_ind`, a loadable reference), `muril.py` (V1 / V2 inference, discontinued; `spelling_ranker/` builds on it), `rule_chunker.py`, the 425-row token gold, the final_v7 run (`experiments/final_v7/`) | how a span is spoken |
| `frontend/` | how a span is spoken: `settings.py` (every `RIME_*` switch), `renderer/` (the span renderer and its rule book; `pipeline.py` composes the whole frontend), `planner/` (P1, and `sense_pair.py` / `sense_mlm.py` for short-form meanings), `common/` (transliteration, names, short forms, the input sanitizer) with `common/reading/` (the reading library), `data/` (every lookup table), `fallback/`, `bridge/` (delivery to base OmniVoice, the older voice path), `questionnaire/` (study code that writes rules for a new language) and the opt-in `retrieval/`, `editor/` | tagging decisions, scoring |
| `eval/` | the eval sets (`data/`: clean, dev-R, hand-written, hard) and their generator, curation and review; the scorers (`scoring/`, with `appendix_a.py` for the end-term selection); the benchmark runner (`runner/`: `systems.py` lists the systems under test, `part2_frozen.py` speaks through Part 2's submitted inference, the bench's default voice and the end-term outputs' (`generate.py`), `part2_voice.py` through Part 2's development folder (`TTS_VOICE=part2`, not shipped)); `release/` (the code archive subset, the weights list); the studies | the systems under test |

Two more top-level folders are not components. `spelling_ranker/` (a LoRA adapter and scoring head on the tagger's MuRIL that ranks IndicXlit's
spellings; it imports `tagger` and `frontend`, nothing imports it, and it is outside the layering test) is in `pyproject.toml`'s package list.

Folder names are the import names. `pip install -e .` once and every `python -m ...` works from any directory.

## Import direction

```
shared  ◄──  tagger  ◄──  frontend  ◄──  eval          dataset_generation ──► shared, frontend
```

- `shared` imports nothing from the others. `tagger` imports only `shared`. `frontend` imports `shared` and `tagger` (the composed
  pipeline runs the tagger). `dataset_generation` imports `shared` and `frontend` (the reading library's tables and readers).
  `eval` imports all of them and nothing imports `eval`.
- Scripts under `tagger/data/` may import `frontend` to build data (the token-gold builders use `frontend.common.reading`); the layering test lists this as `DATA_SCRIPTS`.
- No component imports an `experiments/` folder. Tests and experiments may import anything.
- `shared/tests/test_layering.py` enforces this for the five components (`TOPS`); `spelling_ranker/` is not in it.
- Inside `frontend/`, `common/` is the bottom layer: no runtime file of it imports `renderer/`, `planner/` or `fallback/`
  (`test_layering.py`). The language registry and the lookups built on it (`frontend/common/scripts.py`: `registry`, sentence
  marks, lexicon rows, `cue`) read the renderer's rule book, where a language is declared, through `scripts.provide`, which
  `frontend/__init__.py` sets before any `frontend.*` module runs; the renderer is imported on the first lookup. Importing
  `frontend.renderer.pipeline` or `render` loads neither the legacy `frontend/common/reading/languages/` nor its `rulebook/`.

## Where to look

| Topic | Doc |
|---|---|
| what Part 3 builds, the pipeline, current and removed components | [part3_overview.md](part3_overview.md) |
| results, each with its run and ledger entry | [results.md](results.md) |
| class set, seeds, paths, job helpers | [shared.md](components/shared.md) |
| training data: real pool, synthetic, open-model labels | [dataset_generation.md](components/dataset_generation.md) |
| the tagger (final_v7, the shipped checkpoint; `m_ind` as reference), the 425 token gold | [tagger.md](components/tagger.md), tag sets [tags_v7.md](components/tags_v7.md), [tags.md](components/tags.md), [tags_v6.md](components/tags_v6.md) |
| the planner, the span renderer, the reading library, the bridge | [frontend.md](components/frontend.md) |
| the fallback | [fallback.md](components/fallback.md) |
| experimental pronunciation editor: learned edit selection, fixed execution, change from the original pipeline | [editor architecture](research/editor/pronunciation_editor_architecture.md) |
| eval sets, generator, scoring, the benchmark | [eval.md](components/eval.md) |
| past experiments, the ledger | [experiments.md](experiments.md), [LOGBOOK.md](LOGBOOK.md) |
| the GPU cluster | [cluster.md](cluster/cluster.md) (rules), [cluster_reference.md](cluster/cluster_reference.md) (reference) |
| what was removed or moved | [archive/README.md](archive/README.md) |

## Label sets

The tagger is trained on schema v7 and hands the span renderer the v16 label strings; the eval sets keep a coarser 14-class
view. Each maps onto the next (v7 to v16 to 14 classes), never back. Never edit a label set in place: a new schema gets a new
module.

| Set | Defined in | Used by |
|---|---|---|
| **v7**: `PARENT.LEAF[.VALUE]` BIO labels, 15 leaves, five context sub-heads, reading language relative to the pair (`native`, `en`) | `shared/tags_v7.py` ([tags_v7.md](components/tags_v7.md)); labelling prompts in `dataset_generation/data/final_v7/` | the tagger's training data and its heads |
| **v16 renderer labels**: `HI` / `EN` / `TA` for a plain word, `B-` / `I-<leaf>.<lang>` for a span, plus the context value and its probability | the leaves of `shared/tags_v7.py` (`to_v16`); the leaf set of prompt v5a ([tags_v5.md](components/tags_v5.md)) | what `tagger/v7.py`, `tagger/mind.py` and `tagger/rule_tagger.py` output and the span renderer and the planner read (`RIME_ATTRS` turns the context values off) |
| **`TAGGER_CLASSES`** (14 types) + `lang` in en / hi / ta | `shared/semiotic.py` ([tags.md](components/tags.md)); `tags_v7.TO14` maps the leaves onto it | the eval sets' gold, the 425-row token gold, harvest |
| v6 parents, leaves and attributes | `shared/tags_v6.py` ([tags_v6.md](components/tags_v6.md)) | `m_ind` (reference only) |
| p3 labels (31: `HI EN TA NAME ABBR`, `B-AMT.hi` ...), **obsolete** | the removed regex markup (`docs/audit` @ `b88b2bc`) | the old hand-written replies (`frontend/common/reading/tests/handwritten_eval/`) |
