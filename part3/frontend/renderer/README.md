# frontend/renderer: the span renderer

The renderer of the final system (after the final_v7 tagger, `tagger/v7.py`, and the planner, `frontend/planner/README.md`). It reads each tagger span by its v16 class, its
reading language and its context attribute, and says it. The engine holds no written shape and no word of any language: those
live in the Starlark rule book [`rules/`](rules/README.md) (layout, how a span is read, declaring functions, pitfalls).

| file | does |
|---|---|
| `render.py` | `render(raw, labels, pair, word_native, name_translit, trace=, attr_p=, conf=, reader=, v14=)`: the composed reply |
| `spans.py` | the tagger's BIO labels (`B-ORDINAL~fem`) -> spans with class, language, attribute |
| `book.py` | loads and caches the rule book (`outputs/renderer_book/book_<hash>.json`) |
| `grammar.py`, `values.py` | the class grammars and the value builders `value=` calls |
| `engine.py`, `expr.py` | readers and their cases; the safe expression language of `when` / `let` / `say` |
| `lexicons.py` | lexicons filled from the shared tables in `frontend/data/` (`table_lexicon`) |
| `numerals.py` | one face over each language's number core (`engine().numerals(code)`); the Indic script blocks and the language registry are `frontend/common/scripts.py` |
| `codes.py` | Python readers the languages call by name: codes said character by character, e-mail / UPI, URLs, versions |
| `plain.py` | words that are not facts: transliterated, lower-cased, hashtags, symbols |
| `pipeline.py` | the final system composed: `SpanFrontend` (sanitizer, tag seam, xlit seam, fallback `reader`, planner + renderer), `build_frontend` (loads the tagger, IndicXlit and the E4B fallback, warmed once); adapters `StoredTags`, `LiveXlit`, `StoredXlit` |

`render_tagging(tagging, ..., reader=None)` takes the fallback (`frontend/fallback/README.md`): after a first pass the spans no rule parsed go to
the reader and come back through the `llm` link; with `reader=None` the text is the rules' alone. Switches are read in `frontend/settings.py`.

Run: bench frontend `spans` (`OUT_DIR=DIR python -m eval.runner.bench run spans e2e|decode`, `eval/runner/README.md`).
Check: `pytest frontend/renderer/tests`. Map: `docs/components/frontend.md`; results: `docs/results.md`.
