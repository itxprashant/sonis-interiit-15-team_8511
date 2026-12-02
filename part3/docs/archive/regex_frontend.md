# Regex frontend (`frontend/regex_based/`)

The rule-based frontend: one module per class for the written side (parsers), one package per language for the spoken side
(readers and words), one main file that routes each tagged span and assembles the speakable text, and lookup tables as TSV
files in `frontend/data/` (one folder for both frontends). To add a language: [regex_new_language.md](regex_new_language.md). The map of files, the full processing pipeline and the table
inventory are in **`frontend/regex_based/GUIDE.md`**; this page is the short version. Overview of both frontends:
[frontend.md](frontend.md).

```
frontend/regex_based/
  render.py        the main file: render(raw, labels, pair, ...) -> speakable text; safety nets; baseline reading
  route.py         tagger tags (TAGGER_CLASSES + lang) -> reader kinds; span cutting; the unreadable-span report
  parse.py         parse_fact(kind, text) -> spec, and the order the readers' rules are tried in
  readings.py      canonical(spec, lang): one composition for every language / accepted(spec)
  tokens.py        pretokenize, punctuation split, labelled items
  tables.py        loaders for the tables in frontend/data/
  rule_labels.py   rules-only labels (no trained tagger): the `rules` benchmark frontend and the `safe_speak` fallback route
  spoken_text.py   detag, listener-style normalisation (scorer helpers)
  pipeline.py      Frontend (tagger + transliteration + optional fallback; `speak`, `safe_speak`, opt-in `sanitize`), build_frontend
  __init__.py      namespace() / load_into(): the legacy one-dict API (scorer, data tools, WFST tests)
  rules/           THE RULEBOOK (Starlark): index.star, common/<CLASS>.star, en/ hi/ ta/ (language.star, <CLASS>.star, Python fallbacks)
  rulebook/        loads and runs the rule files: loader, expression language, trace, report
  languages/       the engine's view of the rulebook's languages: base.py (the interface), cues.py (written cue keys)
  verbalisers/     english.py hindi.py tamil.py: number words
  tags/            money clock dates cardinal ordinal fraction measure range score identifier email abbreviation name letters plain source_money
  markup/          synthetic templates: markup parser, slot samplers, reply builders, romaniser (not part of the frontend)
  tests/           run_all.sh, test_adapter.py, handwritten_eval/, baseline.json, orig/
```

## Use

```python
from frontend.regex_based.render import render
text = render(raw, labels, pair, word_native, name_translit)     # labels: one per whitespace word, B-MONEY.hi / HI / EN / TA

from frontend.regex_based.parse import parse_fact                # "₹2.5 cr" -> {"type": "amount", "v": 2.5, "scale": "crore"}
from frontend.regex_based.readings import canonical, accepted    # spec -> "ढाई करोड़ रुपये" / every accepted reading

from frontend.regex_based import namespace                       # legacy: one dict of names (lib["render"], lib["canonical"] ...)
```
The composed system with the tagger, transliteration and the LLM fallback: `frontend.regex_based.pipeline.build_frontend`.
The value scorer built on the parsers is `eval/scoring/p3.py`.

## Truth

| What | Where |
|---|---|
| labels -> speakable text | `render.render` (tagger labels), `render.render_reader_labels` (reader labels) |
| tagger tag -> which readers to try | `route.reader_kinds`, `tags/range.readers` |
| written form -> spec | `parse.parse_fact`; the parse rules in `rules/common/<CLASS>.star` and `rules/<lang>/<CLASS>.star` (format: `rules/README.md`) |
| canonical reading of a spec | `readings.canonical` -> the readers in `rules/<lang>/<CLASS>.star` |
| a word a language writes (ordinal endings, clock words) | `cue(...)` in `rules/<lang>/<CLASS>.star`, keys in `languages/cues.py` |
| which rules read a fact | `render(..., trace=t)`: `t["rendered"][i]["rules"]`; `python -m frontend.regex_based.rulebook.report`; eval usage: `frontend/experiments/rulebook_parity/coverage.py` |
| every accepted reading (Appendix B) | `readings.accepted` |
| a fact no rule reads | `render.baseline_reading` (no fallback) or the escalator (`docs/components/fallback.md`) |
| a word, a unit, a short form, a title | `tags/plain.py` (a unit word on PLAIN is not spoken; `spell_unit` for MEASURE / FRACTION units; `expand_short_forms`), `tags/abbreviation.py`, `route.py` (short forms on ABBREVIATION and, unless `RIME_PLAIN_SHORT=0`, on PLAIN words, via `frontend/common/short_forms.py`) |
| a score, ratio or `24x7` | `tags/score.py` (tagger v5 `SCORE`) |
| a MONEY span with native words (`RIME_SOURCE_READER=1`, opt-in) | `tags/source_money.py`, `route._source_money` |
| names | `frontend/common/names.py` + `frontend/data/names.tsv` |
| markup (`{AMOUNT.hi}`, `[english]`, `<Name|native>`) | `markup/parse.py`; spec `dataset_generation/data/synthetic/v3/SPEC_v3.md` |

## Changing it

Edit the rule file that owns the written form or the reading, or the table (`GUIDE.md` §7), then `frontend/regex_based/tests/run_all.sh`
and `pytest frontend/regex_based/tests/test_adapter.py`. A changed canonical reading shows up in
`python frontend/regex_based/tests/baseline_snapshot.py compare`; regenerate `baseline.json` only after review and
update the golden cases that encoded the old convention. Both frontends must give identical text on `eval/data/clean`
wherever nothing was meant to change (`docs/maintaining.md`). Red-team findings go into the owning module and table,
not into a new file.

History: the renderer was seven exec'd layers until 2026-11-06 (`docs/archive/README.md`); the v2 design and its invariants are
`docs/archive/reports/regex_renderer_v2.md`.
