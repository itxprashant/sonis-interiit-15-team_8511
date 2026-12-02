# frontend/fallback: the parse-only LLM fallback

A span that no rule could parse is read by a small LLM instead of the baseline reading (digits and capitals spelled).
Nothing else goes to the model.

**What is sent.** After the first render pass, the spans whose class grammar, resolver and trim links all failed (the
renderer's `failed` list). With a reader loaded, that list also holds (the assembled pipeline's routing of genuine errors,
2 Dec): a span whose trim, parts or capitals link would leave a Latin word, or a scale, currency or minor-unit word, outside
its reading (the renderer defers it to the model and renders the reply again); a SHORT or TITLE span its resolvers cannot
read (an `llm` link before `baseline`; a TITLE written only in full words, `டாக்டர்`, is not sent); an ID span that failed
every code grammar and is no bare code (`13 Pro+`, `COMVEX'23`: sent as a CARDINAL when it holds a digit, else as a short
form). Never sent: a span the rules parse (however unsure the tagger was), plain words, a span with no Latin, Devanagari or
Tamil letter or digit, PHONE, a bare-code ID, EMAIL, NAME and ABBREVIATION. Code decides what it can first (`choices.options`): a number is locked, a table acronym is spelled, a
span with one possible reading needs no model. The model fills only what is left (free words between locked pieces, a
pick among code-made readings). A parse-failed span with Latin letters and no digit (`Rcpt.`) has no code-made options: the model writes it freely under the ordinary 14-shot prompt; a SHORT or TITLE span with no digit goes as reason `abbr`, written freely in at most five words; every span with options gets the ODD prompt.

**The model.** Gemma 4 E4B, bf16, prompted, **no adapter** (the LoRA route was removed: its adapter was trained on Claude
text and must not ship). In process through transformers, one greedy reading per span (`FastProposer`), under an xgrammar
grammar that allows spoken words only, in the right script. vLLM cannot load E4B. About 16 GB of GPU memory on top of the
tagger and the voice. 65 ms a span on an A100 (`eval/experiments/fallback_speed/`).

**Switches.**

| switch | meaning |
|---|---|
| `RIME_FALLBACK=on` (default) / `off` | `build_frontend` and the bench pass a reader or not; `off` is the ablation: the text is the rules' alone |
| `FB_LLM=<dir>` | the E4B folder; required when the fallback is on (no default path); bench `FAKE=1` needs none |

`build_frontend(..., fallback=, fallback_dir=)` overrides both; `reader.build_reader` builds the shipped setup (`SHIPPED`: ODD prompt with 26 shots,
14 shots for the ordinary prompt, 64 new tokens, sdpa, every `FastProposer` part on) and warms it once.

**Prompt.** `frontend/fallback/prompt.py`, sha256
`d5a5ad1a27fad29bafac6cff2afad45834fa54c6b2ca1c88f0b8bb81c3aea64e` (since 2 Dec evening also the word fallback's `XLIT_SYSTEM` and `XLIT_SHOTS`; `ODD_RULES`, 26 example shots `SHOTS_ODD`; the value
in `docs/release/freeze_part3.txt`, pinned by `eval/tests/test_freeze_pins.py`). The shots
are invented; no span is taken from an evaluation set. `tests/test_examples.py` checks that code makes options for every shot (parts or readings) and that each
shot fits its own grammar.

**Trace and meta.** Per span: `llm_reason` (`parse` or `abbr`), `llm_reading`, `llm_ms` in the render record. Per run: `reader.summary()` /
`fe.fallback_stats()`: `spans_sent`, `spans_read`, `ms_per_span`, `warmup_s`; the bench writes them under `fallback` in its meta.

**Files and tests.** `docs/components/fallback.md` lists the files. `pytest frontend/fallback/tests` runs on a CPU with
`FakeProposer` (a stand-in with no model: digits and words as plain English), so the path is tested without weights;
`test_examples.py` needs `xgrammar` for the grammar half.
