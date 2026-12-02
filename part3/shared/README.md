# shared

What several components need and nobody owns: the semiotic class set, the tag schemas (`tags_v6.py`, `tags_v7.py`), seeded RNG, repo paths, digit folding, the JSONL rule (`jsonl.py`), the chat client (`llm.py`), and `jobs/`
(`sync.sh` rsyncs the repo to the cluster, `serve_vllm.py` starts vLLM with the broken flash_attn hidden, `common.sh` holds shared job functions). Imports nothing from the other
components. Map: [docs/components/shared.md](../docs/components/shared.md). Tests: `shared/tests/` (also the layout guards).
