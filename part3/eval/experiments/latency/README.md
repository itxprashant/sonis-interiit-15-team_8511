# Single-reply latency

**Question.** What does a caller wait for, one reply at a time, with the models loaded and warm? For the final Part 3 system, for the
Appendix C baseline (Sarvam-M), and for the voice step with and without the bridge.

**Inputs.** 50 replies of `eval/data/clean` split `test`: 25 per pair, chosen by `rng_for("latency", pair)` (seed 4), the same for every
mode. For `ours` and `sarvam`, five more per pair (never measured) warm the models up first. `tts` has no such set: it speaks four of the measured replies (the first two and last two of the list, each plain and bridged) once and discards the timings, then measures all 50, those four again included. Models come from the bench's env vars (`eval/runner/config.py`):
`TAGGER_DIR`, `ENCODER`, `MLM`, `XLIT_DIR`, `FB_LLM`; `LLM_URL` for the baseline; `OMNIVOICE`, `REF_DIR` / `VOICE_DIR` for the voice.

## What is measured

**`ours`**: `build_frontend` as it ships (B_s4 tagger, sanitizer, P1 planner, span renderer, IndicXlit + MuRIL rerank, parse-only E4B
fallback), called as `fe(raw, pair)`, one reply per call. Times are wall ms with `torch.cuda.synchronize()` around each timed call.
Stages are timed by wrapping methods of the built frontend; `frontend/` is not edited.

| key | what |
|---|---|
| `total_ms` | the whole `fe(raw, pair)` call |
| `sanitize_ms` | `SpanFrontend._clean` |
| `tag_ms` | `SpanFrontend._tag` (the tagger) |
| `xlit_ms` | `SpanFrontend.xlit_of` (short forms, names, IndicXlit, MuRIL rerank); `xlit_nbest_ms` (IndicXlit) and `xlit_rerank_ms` (MuRIL) are parts of it |
| `render_ms` | `SpanFrontend.render` without the fallback; `planner_ms` (the P1 planner) is a part of it |
| `fallback_ms`, `fallback_spans`, `fallback_ms_per_span` | `Escalator.decide` + `read`: spans no rule could parse, sent to E4B |
| `other_ms` | total less the five stage keys (glue in `__call__`) |

The summary also has the fallback's totals over the measured replies (spans sent, ms per span), its warm-up seconds
(`SpanFrontend.fallback_stats()`), `load_seconds` (building the frontend, warm-up included), the settings in force
(`SpanFrontend.meta()`), GPU name and torch version.

Before each reply the transliterator's per-word caches are cleared (`Transliterator._cands`, IndicXlit n-best; `_wp`, MuRIL word
pieces), so a word seen earlier costs its full price. Rule-book, table and compiled-grammar caches and the fallback's prompt prefixes
are start-up state, filled by the warm-up and kept, as in a running service; a grammar first needed in the measured run is compiled there.

`same_as_scored`: with `--run`, how many of the measured replies equal the run's `spans@e2e` output (`scored_compared` = how many
were in the run). The run tagged in batches and this tags one reply at a time, so a rare difference is padding noise, not a bug.

**`sarvam`**: the Appendix C baseline on a local vLLM server (`LLM_URL`), streamed. The request is the bench's
(`eval.runner.frontends.appendix_c_prompt`, `shared.llm.chat_body`: one user message, greedy, thinking off, 1024 tokens, seed 0) plus
`stream: true` and `stream_options.include_usage` (token count only). `first_token_ms` is the time to the first content chunk,
`total_ms` the time to the last. `output` is `appendix_c_output` of the completion (`same_as_scored` against `baseline@e2e`).

**`tts`**: the same texts through OmniVoice, one at a time, same seed per reply: *plain* is `bridge.speak(enabled=False)` (one
`model.generate`, what the bench does with `RIME_BRIDGE=0`), *bridge* is `bridge.speak` with a prepared voice. Texts: the run's
`spans@e2e` (with the render traces the bridge reads in the bench) if `--run` is given, else the `output` of `latency_ours.json` in
`--out`. Keys: `<path>_total_s` (wall seconds to the finished waveform), `<path>_ttfa_s`, `<path>_rtf` (total over audio seconds).
Time to first audio: for *plain* the call returns one waveform, so it equals the full synthesis. For the *bridge*, `bridge.speak` also
returns the whole waveform at the end, but it reports each call through `on_call`; `ttfa_s` is the time until the first call's audio
exists, which is when a player fed from `on_call` could start. Voice preparation (calibration) is once per voice and is reported apart
(`voice_prepare_seconds`). Not run under `FAKE=1`.

## Run

```
python -m eval.experiments.latency.measure ours|sarvam|tts --out DIR [--run BENCH_RUN] [--per-pair 25] [--warmup-per-pair 5]
FAKE=1 python -m eval.experiments.latency.measure ours --out DIR      # no models: gold tags, identity xlit, FakeProposer (pipeline check only)
submit -v TAG=v1,RUN=$W/holy_out/<run> eval/jobs/latency.sh            # standard queue, 1 GPU, 1 h; MODES=ours+sarvam+tts by default
```

The job starts the vLLM baseline server only for `sarvam`. Run `ours` before `tts` when no `RUN` is given (the default order does).

## Output

`$W/latency/<TAG>/latency_ours.json`, `latency_sarvam.json`, `latency_tts.json` (and `log_<mode>.txt`, `vllm_baseline.log`). Each has the
settings, `summary` (`all`, `hi-en`, `ta-en`: mean, median, p90, min, max per key) and `rows` (one per reply). JSON is written with
`ensure_ascii=False, sort_keys=True`. Test: `pytest eval/experiments/latency` (FAKE `ours` on four replies).
