# dataset_generation

Where text comes from. Five products, all under `data/` (code **and** output):

- **Real tagging pool**: fetch public corpora -> assemble `KEEP_CELLS` -> 85/5/10 split (seed 4).
  `data/harvest/` -> `data/tagging_pool/` (gitignored). `data/recreate_tagging_pool.sh`, `data/pack_tagging_pool.sh`.
- **Claude-written templates**: only `data/synthetic/templates_all.jsonl` (read by `eval/generator` to dedupe) and `v4/acronyms.py` + `v4/lexicon/acronyms_curated.tsv` (read by the frozen `frontend/experiments/rule_audit`) remain; the rest (v3, v4 harness, specs, templates, `check_data.py`) was removed 2026-11-29 (`docs/archive/README.md`).
- **Gemma-labelled training set**: real replies -> clean -> tag with Gemma 4 31B -> confidence mask. `data/gemma_labels/`
  (output in `dataset_generation/data/gemma_labels/out/`). It trained V1 / V2 (`docs/components/tagger.md`).
- **Final tagger training data**: `data/final_v7/` relabels stored rows with Gemma 4 31B and Qwen (both must agree), mines licensed real text, has Gemma write replies for thin leaves and values, and adds
  code-made value swaps and gazetteer name swaps -> `train_v7` (127,947 rows) for final_v7 `B_s4`; the endterm retrain mix is C2. Provenance and prompt SHAs: `data/final_v7/MANIFEST.md`; tests `data/final_v7/tests/`.
- **Reader research builders** (opt-in, no default): `data/retrieval_research/` (source-preserving extraction, grouped splits) and `data/pronunciation_editor/` (constructed edit pairs with exact fact/edit targets). Bulk versions are ignored; see each README.

Map and commands: [docs/components/dataset_generation.md](../docs/components/dataset_generation.md). Tests: `pytest dataset_generation/tests dataset_generation/data/final_v7/tests`.
