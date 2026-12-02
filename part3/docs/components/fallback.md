# Fallback (`frontend/fallback/`)

The parse-only fallback: a span **no rule could parse** goes to Gemma 4 E4B (prompted, no adapter) under an xgrammar grammar that
allows spoken words only. What is sent, the model, the switches, the prompt and the trace: `frontend/fallback/README.md`. The pipeline it sits in: [frontend.md](frontend.md).

| File | Does |
|---|---|
| `escalator.py` | `Escalator(proposer)`: `decide(words, labels, pair, parse_fail)` makes a request per parse-failed span (reason `parse`; `abbr` for a SHORT / TITLE span with no digit; never PHONE, ID, EMAIL, NAME, ABBREVIATION, plain words or a span with no letter or digit); `read(reqs)` -> request + `reading`, `core`, `ms`; `stats` counts `sent`, `read`, `ms` |
| `choices.py` | `options(req)`: what the model may say when code can decide it. A span with a digit never gets free generation: its number words come from the renderer's parser (one reading -> no model; several -> the model picks; a number then unknown words -> a `Template` with the number locked and the words free; a number then a table unit -> code). A LETTERS span is spelled by code, the model picks letters or word per token. A span with no digit and no Latin letter is said as written. The module docstring lists every case |
| `grammar.py` | `build(tag, lang, pair)` -> EBNF: words only, right script, the renderer's number words; `choice_grammar` / `template_grammar` / `ebnf_for(req)` for code-made readings; `leaks()` |
| `prompt.py` | the ODD prompt (`ODD_RULES`) + 26 invented example shots (`SHOTS_ODD`), used for spans with code-made options; the ordinary 14-shot prompt for a span with Latin letters, no digit and no options; the reply with `<<span>>` marked, type and lang |
| `propose.py` | `HFProposer` (transformers + xgrammar logits processor; the base of `FastProposer`), `FakeProposer` (no model: CPU tests, bench `FAKE=1`), `_load_causal`, `_stop_ids` (also used by teammates' studies) |
| `fast.py` | `FastProposer`: the reader that ships (shared KV prefix, forced tokens, grammar compiled in a thread, `torch.compile`; one greedy reading; `warm()` at start-up). 65 ms a span on an A100: `eval/experiments/fallback_speed/` |
| `reader.py` | `build_reader(model_dir, fake=)`: the shipped setup (`SHIPPED`: ODD prompt with 26 shots, 14 shots for the ordinary prompt, 64 new tokens, sdpa) as an `Escalator` over `FastProposer` (model folder `$FB_LLM`) or `FakeProposer`; warms it once |

Tests: `frontend/fallback/tests/` (`test_escalate.py`: what is sent, option lists, `FakeProposer` through `render_tagging`;
`test_examples.py`: every shot is cut into parts and fits its grammar, needs `xgrammar`).

**Removed (the 29 Nov restructure and the end-term clean-up):** the confidence trigger (per-class tau, `thresholds.tsv`), the plain-word and abbreviation triggers,
`VLLMProposer`, k-sample reranking, the LoRA adapter route (its adapter must not ship), `RecordingProposer` / `CachedProposer`,
and three studies: escalation (proposer accuracy, thresholds, LoRA), fallback_thresholds and fallback_interp. Their code and
paths: `docs/archive/README.md`. `eval/experiments/fallback_rescore/` stays (it rescores saved outputs of the removed LoRA run).
**Removed on 1 Dec:** `rerank.py` (`Reranker`, a third copy of the MuRIL pseudo-log-likelihood loop that only
`spelling_ranker/train/train.py` used); its scorer is now `frontend/common/mlm_scorer.py` ([frontend.md](frontend.md)).
