# Frontend

Agent map for `frontend/`: how a tagged span is *spoken*, and the composed system. Code is the source of truth.

Opt-in research on this tree (`editor/`, `retrieval/`, `experiments/pronunciation_editor/`, `experiments/retrieval_research/`) is not part of the default pipeline. Its notes and commands are in
[research/editor/frontend_commands.md](../research/editor/frontend_commands.md).

**The final system** is the sanitizer, the final_v7 tagger (`tagger/v7.py`), the P1 planner `frontend/planner/`, MuRIL short-form meanings, the span renderer `frontend/renderer/` and the fallback, composed by `build_frontend` in `frontend/renderer/pipeline.py`. The pipeline picture and the label sets are in [part3_overview.md](../part3_overview.md) and [architecture.md](../architecture.md); this page is the map of the folder. Removed code (WFST, regex renderer, sense resolver, phrase handoff): `docs/archive/README.md`. The reading library (`frontend/common/reading/`) is what the span renderer and the p3 scorer still use of the regex renderer.

## Layout

```
frontend/
  data/           EVERY lookup table, one flat folder: reading tables, names.tsv, titles / acronyms (reading policy), short_forms.tsv,
                  measure_units.tsv, months.tsv, numerals.json; the build scripts
  common/         labels.py (the tagger's joint labels), numerals.py, names.py, short_forms.py, lexicon.py (loaders over data/),
                  name_reader.py (how a NAME is said: the names table, the gazetteer lexicon and phrases, titles, short forms,
                  acronyms, IndicXlit with a letter guard; `RIME_NAMES`),
                  indicxlit.py + xlit_rerank.py (transliteration), sanitize.py (input sanitizer, `voice_text` output check),
                  mlm_scorer.py (`MaskedLMScorer`: the one MuRIL masked-LM scorer of the transliteration rerank, the short-form
                  meanings and spelling_ranker's baseline), scripts.py (the Indic script blocks and the language registry; its
                  rule-book lookups read the renderer's book through the provider `frontend/__init__.py` sets: common imports
                  nothing above it)
  common/reading/ the reading library: parse, readings, tables, tokens, spoken_text, romaniser, tags/ (the parsers and accepted readings the span renderer and the scorer still call), verbalisers/,
                  rulebook/ + rules/ (Starlark; rules/README.md), languages/ (the legacy rule book: the p3 scorer, and `parse.py`'s cue words, which the
                  fallback's `choices.py` reaches: about 56 ms once at start-up; importing `pipeline` / `render` loads neither,
                  `shared/tests/test_layering.py`), expr_subset.py (the safe expression subset both rule books check);
                  `namespace()` / `load_into()` give its names to the p3 scorer
  planner/        P1 meaning rules before the renderer (decisions D7, D12 to D18) and the short-form meaning rankers `sense_pair.py` / `sense_mlm.py` (`RIME_SENSE`): README.md
  renderer/       THE renderer + `pipeline.py` (the composed system): reads v16 spans + attributes; the engine holds no word of any
                  language; rules/ = the Starlark rule book (rules/README.md); tests/; runner frontend `spans` (with the planner; `spans_noplan` without)
  bridge/         delivers the spoken text to OmniVoice with the study's arrangement "B": the older voice path, used only with `TTS_VOICE=omnivoice`; README.md
  fallback/       the parse-only E4B fallback (on by default, `RIME_FALLBACK=off` = ablation): README.md, docs/components/fallback.md
  settings.py     `RenderConfig`: every environment switch of the frontend, read in one place (below)
  questionnaire/  Member C's questionnaire study code
  retrieval/      opt-in verified example bank, conservative reading checks, evidence-conditioned public-MuRIL LoRA scorer
  editor/         opt-in learned edit selection over rule-enumerated source edits (README.md)
  experiments/    frozen past work (index: docs/experiments.md). Some import removed code: run those on `docs/audit`
```

## Use

```python
from frontend.renderer.pipeline import build_frontend
fe = build_frontend(ckpt, xlit_dir)      # tagger/v7.py V7Tagger (final_v7 B_s4) + transliteration + span renderer
spoken = fe("Aapka OTP 4821 hai", "hi-en")
fe.batch(raws, pairs)                   # one tagger call for the batch; fe(raw, pair) is a batch of one
# the stages apart: tagger.load(ckpt).decode([words], [pair]) -> [TagResult(labels, attrs, attr_p, conf)]; then
# render(raw, labels, pair, word_native, name_translit, attr_p=...) (eval/runner/frontends.py SpanRenderer shows the join)
```
The benchmark composes tagger, transliteration and renderer in `eval/runner/` (`prep.py` stages `tag` and `xlit`, `frontends.py`
`SpanRenderer`); `docs/components/eval.md`.

## Common

- **Lookup tables** all live in `frontend/data/`. Edit the table, never the code, to add a word.
- **Number words** live in `data/numerals.json` (`python -m frontend.data.build_numerals`); `common/numerals.py` loads it for `eval/generator/readings.py` and the frozen prosody study.
- **Short forms and units.** A unit word on a PLAIN word is not spoken (`12 MG Road`, Hinglish `h` stay as written). Short forms on PLAIN words are expanded from the short-form lexicon by default (`RIME_PLAIN_SHORT=0` turns it off; `renderer/plain.py`), but only the rows marked `on = plain` in `data/short_forms.tsv` (forms that are no word of their own: govt, a/c, chat spellings) and only in the word's own language. The tagger guard: a `tag` row (tab, ref, cod), a short form with several senses (Dr, St, min, CC) and a weekday are read only when the tagger tagged the word (SHORT / TITLE; a weekday only as DATETIME), and a LETTERS span keeps its letters unless the form has its dot (`MG St.`). Tests: `renderer/tests/test_tagger_guard.py`. Which abbreviation rows went where: `docs/research/proposed_abbreviations.md`. Meanings that hang on context: `frontend/planner/README.md`.
- **English words said in Hindi.** `words_said` in `renderer/rules/en/language.star` lists Latin words an English span says in their Hindi form, whatever the class (a money reading, a plain word, the fallback's words): paise is पैसे and paisa पैसा (Member A, 2 Dec; `render.say_words`, after the spans are joined). In a Hindi span the transliterator's table says it (`data/function_words.tsv`, paise is a `hand` row, so a NAME-tagged Paise is पैसे too). Tests: `renderer/tests/test_words_said.py`.
- **Transliteration**: function-word table (`data/function_words.tsv`, a hit skips the model) -> IndicXlit top-8 -> MuRIL masked-LM rerank (lam 0.2,
  `common/mlm_scorer.py` `MaskedLMScorer`, exposed as `Transliterator.scorer`) under `RIME_XLIT=rerank`. The jobs run
  `RIME_XLIT=freq` instead: IndicXlit top-16 -> the frequency spelling ranker on the shared MuRIL-large (`common/spell_freq.py`,
  `weights/spell_freq`; table below). Its training code lives outside frontend, in `spelling_ranker/freq_large/`.

## Learned components and their encoder (2 Dec)

| component | default | encoder | why |
|---|---|---|---|
| tagger | LoRA adapter `weights/tagger_lora_large/tagger_lora_large.pt` (`TAGGER_DIR`; trained as run `tagger_lora_large_r64`) | MuRIL-large (shared, frozen, `weights/muril-large-cased`) + LoRA r64 with its LayerNorms | +12 spans vs C8L on the 7 sets (one seed); C8L (`weights/tagger_v7_C8L/`) swaps in by path (`docs/components/tagger.md`) |
| short-form meanings (`RIME_SENSE=lora`) | 2 adapters, `$SENSE_LORA` = `weights/sense_lora_large_2` (span run 1 + pair run 6 of the large L12, `mean`, margin 2.41) | MuRIL-large + 2 LoRA (r16) | Member A's call (2 Dec): vs the 12-adapter large L12 (`sense_lora_large_a`), dev-R tune 290 vs 290, dev-S 95.13 vs 94.71, hold 111 vs 111, eval validation 2 vs 1 wrong; Dr. has no `dear` meaning (`OVERNIGHT_2DEC.md`) |
| transliteration (`RIME_XLIT=freq` in the jobs; `rerank` when unset) | `freq`: IndicXlit top 16 -> the 6 most frequent -> LoRA r16 + an 8-feature frequency MLP, `$SPELL_FREQ` = `weights/spell_freq`, unsure words to the E4B word fallback; `rerank`: IndicXlit top 8 + MuRIL-base masked LM (frozen) | `freq`: MuRIL-large (shared) + LoRA r16; `rerank`: MuRIL-base, no training | MuRIL-large frozen is worse (Dakshina dev, spelling dev, bench spellings); the large + LoRA spelling adapter (`RIME_XLIT=head`, a research option, weights not shipped) is better but its training pack holds model-written chat turns (PS §9 open) |
| fallback (`RIME_FALLBACK`) | Gemma 4 E4B, prompted | not a MuRIL | a generative parse of spans no rule reads |

## Opt-in options

Each was promoted from a research branch with its own tests; none changes the default text. Turn one on only for the
listening or benchmark check it is waiting for. Evidence: `docs/results.md` and the research notes named below.

| Option | Where | What it does |
|---|---|---|
| `tamil_spelling_punctuation=True` | `Transliterator(...)` (`common/xlit_rerank.py`) | MuRIL sees the question mark or brackets attached to a Roman Tamil word when ranking its IndicXlit spellings (`ottalaama?`); the candidates and every other word are unchanged. Study: branch member_c-retrieval-research, docs/research/tamil_conversational_spelling.md there |
| `RIME_SOURCE_READER=1` | `frontend/renderer/render.py` (`_link_source_reader`), `common/reading/tags/source_money.py` | A MONEY span whose words are already native is read literally, from its own words. Study: `frontend/retrieval/README.md`, `frontend/experiments/source_reader/` |
| English-only reply / Bhojpuri (pair hint, 1 Dec) | `SpanFrontend(...)(raw, "en")` / `(raw, "bho")` (`pipeline.pair_of`: `en`, `english`, `en-en`; `bho`, `bhojpuri`, `bho-en`; never guessed from the script) | `en-en`: tagged as hi-en and relabelled English (`pipeline.relabel`): every fact and word read in English, names as written, nothing transliterated. `bho-en`: tagged as hi-en, the Hindi labels made Bhojpuri, read with the generated Bhojpuri rules (`rules/bho`, outside the registry: `engine.reading`, so hi / ta never see them), Bhojpuri words transliterated as Devanagari. Evidence below the table |
| `RIME_XLIT=top1` / `none` (default `rerank`) | `build_frontend(xlit=...)`, bench `xlit` stage (`frontend/settings.py`) | `top1`: IndicXlit's first candidate, MuRIL not loaded. `none`: no transliteration model: Hindi / Tamil words, names and short forms stay as written. Ablation switch |
| `RIME_XLIT=head` (2 Dec; a research option, weights not shipped) | `build_frontend(xlit="head")`, bench `xlit` stage; weights `$SPELL_HEAD` (else `models/spell_head`): set it yourself; not shipped | IndicXlit's candidates ranked by the spelling adapter (`spelling_ranker/` recipe: LoRA r16 on query / value + one scoring layer) on a view of the shared MuRIL-large (`common/spell_head.py`, `shared/encoder_base.py`) instead of the MuRIL-base masked-LM rerank. With the LoRA tagger it shares the tagger's base (no second encoder); with C8L it opens the shared base once. Trained as run `spell_rawL` (raw MuRIL-large; spelling dev hi 98.30 / ta 98.45 / agent 96.32, the rerank's PLL 92.09 / 96.55 / 95.09). Not yet benched end to end, so not the default |
| `VOICE_GUARD=1` | bench `tts` stage (`eval/runner/audio.py`) | Applies `sanitize.voice_text` to our texts (never the baseline) before the TTS: format residue (emoji, list marks) is removed |
| `RIME_NAMES=table` (default `reader`) | `pipeline.make_name_translit`, `LiveXlit` (`frontend/settings.py`) | The 1 Dec name path: the names table, IndicXlit top-1 for every other word of a NAME; no gazetteer lexicon or phrases, no run, stem or English-ending keys. Ablation of the name reader (below) |
| `RIME_CODES=native` (default `en`) | `frontend/settings.py` | A Hindi or Tamil reply says codes and phone numbers in its own digit words (the ablation of the default) |

**English-only and Bhojpuri (1 Dec).** The two pairs leave hi / ta outputs unchanged on validation (with others) and dev-R; the English rule fixes of the same day (`rules/en/money.star`: an amount under one rupee says its paise only) changed 3 ta-en dev-R replies (zero rupees fifty paise -> fifty paise, the gold's reading). Bhojpuri words are transliterated to Devanagari by the Hindi transliterator (`rules/bho` declares `translit`, `pipeline.XLIT_AS`). English: dev-R tune read in en-en 96.5 facts (the gold's English readings); with the shipped tagger on English text (`langgen/en_probe.py`: 668 dev-R tune replies rewritten in English by Gemma 4 E4B, facts verbatim, 1,017 facts) 95.9 against 97.1 with gold tags (ranges 85.9 / 94.4, dates 92.4 / 94.2; the tagger reads 3/8 as a fraction, a date as a score). Bhojpuri: real speech (Vaani transcripts, held-out half, 137 written forms) 85.4 against 62.8 for the Hindi rules; the Bhojpuri gold (Hindi-proxy readings, validation) 73.4 against 81.2 (`eval/experiments/questionnaire/langgen/RESULTS.md` sections 7, 7b). Tests `renderer/tests/test_extra_pairs.py`.

The input sanitizer (`frontend/common/sanitize.py`) is on by default; `RIME_SANITIZE=0` is its ablation (see the switch table in `frontend/settings.py`).

## Span renderer

`frontend/renderer/`: `render.render(raw, labels, pair, word_native, name_translit, attr_p=...)` (labels carry the attribute after the
language: `B-ORDINAL.hi~fem`) reads each tagger span by its v16 class, its reading language and its context attribute. Every written shape and
every word lives in the Starlark rule book `rules/` (how a span is read, the declaring functions, the pitfalls:
`rules/README.md`); the book is compiled once to `outputs/renderer_book/book_<hash>.json` (`starlark-pyo3` is needed only to
rebuild it; upload the cache to the cluster, whose eval env lacks it). File by file: `frontend/renderer/README.md`. Bench frontend `spans`.

- **Shared tables:** it reads `frontend/data/` and the reading library `frontend/common/reading/`. A reading only this renderer wants
  is a language policy (`units_said` in `<code>/language.star`: kWh said as "kilowatt hours"). Tune on dev-R, never on eval rows.
- **Names (2 Dec, `RIME_NAMES=reader`):** a NAME word is said as `x["names"][core]`, which `LiveXlit` fills with `common/name_reader.make_reader`: the names table, the gazetteer lexicon (`data/name_lexicon.tsv`: Nagar, Salai, Bank; Wikidata and Wikipedia spellings, Gemma's in their gaps), a title or an English short form (Dr, Pvt), a spelled acronym (ICICI), else IndicXlit with a letter guard (a short piece whose top-1 spells its letters takes the n-best candidate that does not). `LiveXlit._name_extras` adds what a run of NAME words fixes (`data/name_phrases.tsv`: Anna Nagar; St before a name Saint, after one Street; Gate No. 4), a glued name's stem (Kamal-kku) and an English name's company ending (Reliance Industries Ltd. -> Limited). A NAME word's own dot (Ltd., Jr.) is no full stop inside a sentence (`render.py`, `name_reader.own_dot`). Tables: `python -m frontend.data.build_name_lexicon`; study and probes: `frontend/experiments/name_path/`; open misses: `docs/wrong_cases.md` WC-N.
- **The composed system:** `frontend/renderer/pipeline.py`: `build_frontend(ckpt, xlit_dir, mlm, encoder)` -> `SpanFrontend`
  (`fe(raw, pair)`, `fe.batch(raws, pairs)`): input sanitizer (`RIME_SANITIZE`) -> tagger (`tagger/v7.py`, labels + `~attr` + `attr_p`) -> IndicXlit + a spelling ranker
  (`RIME_XLIT`: `freq` in the jobs, `rerank` when unset; short forms, names) -> the P1 planner -> `render` (then the short-form meanings, `RIME_SENSE=lora`: two of L12's LoRA adapters on the shared MuRIL-large, `weights/sense_lora_large_2`, over the rules' meaning only when sure, read again) -> the fallback for spans no rule could parse (`tests/test_pipeline.py`). The bench's
  `run spans` / `run spans_noplan` and `xlit` call the same class (`fe.render_item`, `fe.xlit_of`); the bench's `tag` stage loads a
  `.pt` `TAGGER_DIR` through `tagger/v7.py` (an m_ind run dir through `tagger/mind.py`, an ensemble `.json` through
  `tagger/ensemble.py`: research options, weights not shipped). `RIME_ATTRS=0` drops the attributes.
  Seams: **tag**, one method on every tagger, `decode(word_lists, pairs, ids=None) -> [TagResult]` (`tagger/__init__.py`;
  `tagger.load(spec)` picks `V7Tagger` for a `.pt`, `MindTagger` for an m_ind run dir, `RuleTagger` for `rules`; `StoredTags`: the
  bench's `labels_tagger.json` or the gold labels of `@decode`, by `ids`), **xlit** (`for_batch`; `LiveXlit` over a
  `Transliterator`, reply after reply so IndicXlit's n-best cache fills as single calls would; `StoredXlit`: `xlit_<level>.json`),
  **fallback** (`reader`: the E4B reader or none), **sense** (`SensePair`, `SenseRanker` or none; `pick(words, labels, pair, trace=)`). `fe(raw, pair)` is `fe.batch([raw], [pair])[0]`. A reply is rendered once when
  every span parses; only a reply with a parse failure is rendered again with the fallback's readings (1 Dec; the text is the
  same). Speed before / after these changes: `eval/experiments/frontend_speed/`.
- **Fallback (on by default).** `build_frontend` loads Gemma 4 E4B from `$FB_LLM` (an error with no folder; `RIME_FALLBACK=off` skips
  it), warms it once, and passes it as the `reader`: a span no rule could parse is read by it (greedy, one reading), nothing else.
  Per span the trace holds `llm_reason`, `llm_reading`, `llm_ms`; per run `fe.fallback_stats()` gives spans sent, ms a span, warm-up
  seconds (the bench writes them under `fallback` in `meta_spans@<level>.json`, with `settings`). Bench `FAKE=1` uses `FakeProposer`.
  Details and the model setup: `frontend/fallback/README.md`, `docs/components/fallback.md`. Results: `docs/results.md`.

## Settings (`frontend/settings.py`)

`RenderConfig`, a frozen dataclass, holds every environment switch of the frontend; `settings.current()` parses the environment (again
only when a variable changed), `as_meta()` gives the dict the bench writes into a run's meta (`settings` in `meta_spans@<level>.json`).
A constructor argument wins (`SpanFrontend(attrs=)`, `build_frontend(fallback=)`). The table of fields, variables, defaults and accepted
values is in the docstring of `frontend/settings.py`; it is the source of truth.

The parsers differ. Only `1` keeps `RIME_ATTRS` and `RIME_SANITIZE` on, so `true` or `on` switches them off. Only `0` switches `RIME_PLAIN_SHORT` off, so `off` leaves it on. `RIME_BRIDGE` and `RIME_FALLBACK` take the word forms (off for `0`, `off`, `false`, `no` or empty); `RIME_SENSE` takes them too (on = its default ranker) plus a ranker's name. Use `0` to turn any of them off. `RIME_XLIT`, `RIME_CODES`, `RIME_NAMES` and `RIME_SENSE` raise `ValueError` on an unknown value.

## Bridge (the older voice path)

`frontend/bridge/` takes the renderer's spoken text and delivers it to OmniVoice with an arrangement that suits the voice's prompt
(where the calls are cut, the silences held between them, phrase lengths, split guidance, a tightened prompt for a slow voice). It
changes no spoken word. The bench's default voice is Part 2's submitted inference with the bridge off (`TTS_VOICE=part2_frozen`, the
voice of the end-term outputs; `TTS_VOICE=part2`, Part 2's development folder, not shipped, has it off too); the bridge runs
only with `TTS_VOICE=omnivoice`, where `RIME_BRIDGE=0` makes it one plain `model.generate` call (`RIME_BRIDGE` defaults on in
`settings.py`; `eval/runner/README.md`). What it does, its limits and how Part 2 would merge it: `frontend/bridge/README.md`.
Tests: `pytest frontend/bridge/tests`.

## Moving or changing code

The span renderer must give identical text on every row of `eval/data/clean` before and after (`docs/maintaining.md`; FAKE bench
`spans@decode` + `spans@e2e`, diff the outputs). Rule-book change rules: `frontend/renderer/rules/README.md`.

## Retrieval-augmented fallback (opt-in)

`fallback_retrieval.proposer.build_reader()` uses the fast E4B reader with checked examples in the last user turn.
Set `FB_RET_E5` to a local multilingual-e5-small folder for semantic plus fuzzy retrieval. The bundled hi-en and ta-en
banks include native and English readings; other pairs need their own langgen bank. See the [bank audit, validation arms
and run commands](../../fallback_retrieval/README.md).
