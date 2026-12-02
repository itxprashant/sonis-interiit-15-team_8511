# frontend/data

Every lookup table the frontend reads, in one flat folder. TSV, `# ` comment lines first, then a header row.
The span renderer's own words are Starlark in `frontend/renderer/rules/`; these tables are read by the loaders below.

- Loaders: `common/reading/tables.py` (the reading library's tables), `common/xlit_rerank.py` (function_words.tsv), `common/names.py`,
  `common/lexicon.py` (titles, acronyms, acronym_stats), `common/name_reader.py` (name_lexicon, name_phrases), `common/short_forms.py`, `common/numerals.py` (numerals.json; read by
  `eval/generator/readings.py` and the frozen prosody study). Path: `shared.paths.FRONTEND_DATA`.
- Generated here: `numerals.json` (`python -m frontend.data.build_numerals`, from the reading library's verbalisers),
  `acronym_stats.tsv` (`python frontend/data/build_acronym_stats.py`, from the tagging pool), `name_lexicon.tsv` and `name_phrases.tsv`
  (`python -m frontend.data.build_name_lexicon --gemma`, from the name-path study's gazetteer tables: Wikidata labels and Wikipedia
  titles, and Gemma 4 31B-it spellings where they have none; proper nouns only: a common English word, `en_common.txt`, is read by
  IndicXlit; `name_audit_drop.tsv` lists the Gemma spellings an audit judged wrong, left out).
- Tables, by use (all `.tsv` unless noted):
  - numbers and money: `scale_words`, `scale_readings`, `fraction_words`, `currencies`, `amount_per_units`, `number_per_units`, `native_cue_words`, `numerals.json`
  - units: `units`, `unit_words`, `measure_units`
  - dates and time: `months`, `month_names`, `month_surfaces`, `weekdays`, `period_words`
  - short forms, titles, acronyms: `short_forms`, `short_senses` (the meanings MuRIL picks between, `planner/sense_mlm.py`), `titles`, `name_titles`, `acronyms`, `acronym_caps`, `acronym_stats`
  - words and names: `names`, `name_lexicon` and `name_phrases` (the name reader's gazetteer spellings, `RIME_NAMES=reader`), `function_words` (Roman -> native spelling, skips IndicXlit), `bhojpuri_function_words` (never a name, planner D16), `glued_suffixes`, `roman_colliders`, `roman_overrides`, `en_words.txt` (English word list, `build_en_words.py`), `en_common.txt` (its common, not proper, words: lower case in Webster's Second or Zipf >= 4, `build_en_words.py --common`; the name tables leave them out)
  - codes and URLs: `domain_words`, `handle_words`, `url_separators`, `symbol_words`
- `build_abbreviations_csv.py` (every abbreviation-like entry as one CSV) does not run: it imports `frontend.planner.senses`, which is removed (`docs/archive/README.md`).

`short_forms.tsv` column `on`: `plain` rows may rewrite a word the tagger left plain; `tag` rows (a form that is also a word: tab, ref, cod, docs) are read only on a word the tagger tagged SHORT / TITLE. A new row is `tag` unless the form is no word in any of the three languages (the header lists the `when` values).

Add a word by adding a row (a function word only when its spelling has one reading in that language; `common/tests/test_function_words.py`
lists the ambiguous ones). Then `pytest frontend`.

## Per-language overlay (`lang/<code>/<table>.tsv`)

A new language adds files here instead of editing the shared tables. The file has the shared table's layout (comments, header, rows)
and only that language's columns. `tables.rows()` (and `lexicons._measure_rows`, `common/lexicon.py`) merge it by key:
`code` (currencies), `scale` (scale_readings), `written` (units, unit_words, amount_per_units, number_per_units), `month` (month_names), `day`
(weekdays), `symbol`, `key` (measure_units; header row `key surfaces kn_singular kn_plural`). A known key sets the row's non-empty
cells (`surfaces` / `short` / `full` are added to, not replaced); a new key adds a row; every other table (months, month_surfaces,
scale_words, fraction_words, period_words, native_cue_words, titles, acronyms, ...) only gains rows. Columns a row does not
fill read as `""`. Test: `common/tests/test_data_overlay.py`. `short_forms.tsv` (header row `short lang expansion when kind`) and the `*function_words.tsv` tables (the planner's never-a-name list, D16) are read from the overlay too (`common/short_forms.py`, `planner/cues.py`); `name_titles` goes through
`tables.rows`. `names` and `glued_suffixes` are not read through the overlay yet. `RIME_LANG_DATA=<dir>` replaces `frontend/data/lang`
(the questionnaire's fixture and variant roots). No `lang/` folder is checked in. The questionnaire's emitter writes these files (`eval/experiments/questionnaire/langgen/README.md`).

## Licences

`name_lexicon.tsv` and `name_phrases.tsv` adapt Wikipedia titles (CC BY-SA 4.0) and Wikidata labels (CC0), so they are licensed
under CC BY-SA 4.0. `en_words.txt` and `en_common.txt` are filtered from the wordfreq English list (CC BY-SA 4.0; `en_common.txt`
also from Webster's Second, public domain), so they are licensed under CC BY-SA 4.0 too. Every other table is team-written or
derived from the corpora listed in `docs/release/data_manifest_part3.csv`; the folder-level terms are in `NOTICE` (section 1).
