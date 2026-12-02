# Shared

`shared/` holds what several components need and nobody owns. It must stay small and import nothing from the other
components. Rule of thumb: if it has a model, a dataset or a score, it does not belong here.

| Module | Purpose |
|---|---|
| `semiotic.py` | the class set: `TAGGER_CLASSES` (14) and `TAGGER_LANGS` (en/hi/ta), nothing else. `shared/__init__.py` re-exports nothing: import the submodule |
| `rng.py` | `rng_for(...)`, `seeded_shuffle(...)`, `seeded_take(...)`: deterministic RNGs from the repo seed (4). Never use the global `random` |
| `paths.py` | every repo location as a constant (`TAGGING_POOL`, `GEMMA_V1`, `TOKEN_GOLD`, `EVAL_DATA`, ...); `outputs_for(component)` |
| `preprocess.py` | `fold_native_digits` (Devanagari / Tamil digits -> ASCII) |
| `tags_v6.py` | the v6 two-level tag schema (parents, leaves, `ASK` context values, `attr_ok` shape guards), stdlib only; `docs/components/tags_v6.md` |
| `tags_v7.py` | the final tagger's schema: 15 leaves, `PARENT.LEAF[.VALUE]` labels, five subheads (`SUBHEADS`, `DEFINE`), shape gates (`allowed`), relative / absolute language, `to_v16` / `to_v14`; stdlib only (the Gemma / Qwen labelling clients load it); `docs/components/tags_v7.md` |
| `jsonl.py` | `read`, `iter_rows`, `write`, `append`, `dumps`: JSONL with the repo's rule (`ensure_ascii=False`, `sort_keys=True`); live `eval/` code uses it |
| `llm.py` | one OpenAI-compatible chat client over stdlib HTTP: `chat_body` (greedy, thinking off, fixed key order) and `post_chat` (retries); the bench baseline and the eval generator / judge send through it |
| `jobs/` | cluster helpers: `sync.sh` (rsync the code to the sandbox, optionally submit a run), `serve_vllm.py` (starts the vLLM CLI with `flash_attn` hidden), `common.sh` (shell functions the batch jobs source after `cluster.env`: `cuda_uuid_to_index`, `cache_env`, `vllm_wait`) |
| `tests/` | class-set tests (`test_semiotic.py`), v7 schema (`test_tags_v7.py`), the chat client and JSONL rule (`test_llm_jsonl.py`), import direction (`test_layering.py`), doc paths exist (`test_docs_paths.py`) |

Add a module here only when a second component needs it (move it, do not copy it).
