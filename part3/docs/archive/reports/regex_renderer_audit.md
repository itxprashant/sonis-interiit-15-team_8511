# Regex renderer: structure audit and the language refactor (2026-11-27)

> **Update, same day.** The per-language packages described in section 3 (`languages/<lang>/words.py`, `read.py`,
> `context.py`) were then moved into the rulebook, `frontend/regex_based/rules/` (Starlark rule files, format in its
> `README.md`), together with the parse rules of `tags/`. The findings in section 2 stand; for the current layout read
> `frontend/regex_based/GUIDE.md`.

Branch `refactor/regex-renderer` (from `origin/main` at `10db99d`). This report records how `frontend/regex_based/` was
organised, what made a new language hard to add, what the refactor changed, how the change was shown to be behaviour-neutral,
and what is still loose. The resulting structure is in `frontend/regex_based/GUIDE.md`, and the steps for a new language are
in `docs/components/regex_new_language.md`.

## 1. Summary

- **Before.** The renderer was organised by class (`tags/money.py`, `tags/clock.py` ...). Inside each class module, every
  reading branched on the language: `HI.x if lang == "hi" else TA.x if lang == "ta" else EN.x`. Outside `verbalisers/`,
  367 lines in 23 files (code and docstrings, comment-only lines excluded) held a `"hi"` or `"ta"` literal, native-script
  text or a script range. Adding a fourth language meant finding and editing them, with nothing to tell you when one was
  missed. After the refactor the same count is 121 lines, almost all in the scorer's `accepted` lists, the tuple table
  loaders and docstring examples.
- **After.** Each language is one package, `languages/<lang>/`, that fills a fixed interface (`languages/base.py`): number
  words, spoken function words, written cue words, one reader per spec type, optional context hooks, and seven pair
  policies. The registry refuses to load a language with a missing part. Tag modules keep the written side (parsers) and
  the scorer's `accepted` lists. `readings.canonical` is one documented composition shared by all languages.
- **Same behaviour.** On 34,314 renders, 5,023 specs read in 3 languages plus their accepted lists, 3,472 parsed surfaces,
  and 4 environment-flag settings, the refactored renderer gives byte-identical output to `origin/main` (section 4).
  `run_all.sh` output is byte-identical. pytest has the same single pre-existing failure.

## 2. Findings on `origin/main`

### 2.1 Language knowledge had no home

Every class module mixed three jobs: parsing the written form, reading the value in three languages, and listing the
readings the scorer accepts. The language branches were spread across these places:

| Where | What was language-specific |
|---|---|
| `readings.py` | Two parallel base paths (`_base` for Hindi and English, `_base_ta` for Tamil) and four language-gated rules in the middle of `canonical`: Hindi years 1100-1999 (rule 3), English "one rupee" (rule 10), Hindi 24-hour times (rule 12), Tamil price per unit (rule 13) |
| `tags/money.py`, `clock.py`, `dates.py`, `cardinal.py`, `measure.py`, `fraction.py`, `ordinal.py`, `score.py` | `canonical_v1` (Hindi and English interleaved) beside `canonical_ta`; function words as inline dicts (`{"hi": "से", "en": "to", "ta": "முதல்"}[lang]`) |
| `route.py` | Tamil clock case endings, the Tamil date noun join, splitting two merged Tamil amounts; script ranges in `word_lang` |
| `render.py` | Hindi ordinal agreement, Tamil numeric dates, the Tamil `மணி` dedupe, the Hindi danda, Tamil sandhi in `tidy`, the ta-en script guard, script ranges |
| `tags/plain.py` | Untagged numbers read in Hindi for hi-en and in English for ta-en; the lone-symbol words as a tuple table |
| `tokens.py`, `pipeline.py`, `spoken_text.py`, `source_money.py`, `abbreviation.py` | Hard-coded Devanagari and Tamil Unicode ranges and digit offsets |

The same function word was written out many times. The range joiner (`से` / `to` / `முதல்`) appeared as a literal in five
reading functions, four accepted lists and two parse patterns.

### 2.2 No interface between the shared code and a language

- The three verbalisers exposed different functions. `english.year` returns a list, `hindi.year` a string, and Tamil has
  none. Callers reached into internals (`HI.NUM[h]`, `EN.ONES[d]`, `TA.DIGIT[d]`, `TA.HALF_HOUR[h]`).
- An unknown language code silently fell back to English in some places (`else EN`), raised `KeyError` in others (dict
  lookups), and became Tamil in one (`render._apply_policy`).
- Pair handling was a string-prefix test repeated with different defaults: `(pair or "hi-en").startswith("hi")` in four
  places, and a script guess in `render._reading_items`.

### 2.3 Decisions that were real but invisible

These pair-level asymmetries existed only as `if` branches. Each is now a named field on `Language`:

| Decision | Hindi | Tamil | Was |
|---|---|---|---|
| Language of a number the tagger missed | Hindi | English | `plain.py`, three copies |
| Romanised words written in the native script | while rendering, per word | before routing | two different code paths in `render.py` |
| A fact labelled with the other Indic language | kept | read in English | `render._script_guard`, ta-en only |
| Codes read with native digit words | no | yes, in `canonical` (the renderer itself always reads codes in English) | `identifier.canonical_ussd` |
| Units before a glued case ending | spelled | left as written | `route._spell_units` |
| A currency word written in the native script | normalised | said back as written | `money.parse_foreign`, Tamil range only |

### 2.4 Written cue words were scattered and inconsistent

The parsers and the router recognise words such as `baje`, `बजे`, `மணி`, `रुपये` and `तारीख` through about 30 inline regex
literals in ten files. Several lists cover the same concept with different members:

- **Six currency lists:** `route._CURRENCY`, `range.MONEY_CUE`, `money._CURRENCY_WRITTEN`, `money.is_currency_word`,
  `money._currency_stems`, and `parse.CURRENCY_HEAD` / `CURRENCY_TAIL`.
- **Two clock-word lists:** `route._TIME_WORD` accepts `bje` and `o'clock`, but `clock._PERIOD_CUE` does not.
- **Percent ranges:** the percent-range parser (`measure.parse_pct_more`) accepts the joiners `-`, `to`, `se` and `से`.
  The general range joiner also accepts `முதல்` and `தொடங்கி`.
- **The router's fraction words** (`route._HAS_DIGIT`) lack two spellings that `fraction_words.tsv` has (ढ़ाई, देढ़).
- **Financial years:** `cardinal.parse_pre` matches only `FY`, `F.Y.` and `AY`, while `dates.parse_pre` also matches `वित्त वर्ष`.

The refactor keeps each list as its own cue key (section 3), because merging them changes what parses. The differences are
now visible side by side in each language's `words.py`.

### 2.5 Tables keyed by position

`tables.units()` returns `(hi, en_singular, en_plural, ta)` tuples. `symbol_words`, `month_names` and `weekdays` had
`("hi", "en", "ta")` written into the loader. A new column was invisible to the code until each loader and each tuple
unpacking changed.

### 2.6 Smaller findings

- **Unreachable code.** The Tamil branch of `money.canonical_extended` for a price per unit could never run:
  `readings.canonical` rule 13 caught every Tamil amount with `per` first. It is gone now. The Tamil rule became Tamil's
  `amount_per` reader.
- **History-named layers.** `_canonical_v6`, `_accepted_v20`, `_accepted_v6` and `parse_v1` name the round in which
  code was added, not what it does. The canonical side now has `base_reading`, `_extended` and `canonical`. The accepted side
  and the parser names are unchanged (section 5).
- **A crash in an opt-in speaking style (pre-existing, not fixed).** With `speak_policy={"cardinal_date": True}`, a day-only
  date read in English (`8ஆம் தேதி` with the label `.en`) raises `TypeError` in `render._cardinal_date_canonical`, because
  the month is `None`. The harness hits it on 3 Tamil replies.
- **A scorer crash (pre-existing, not fixed).** `accepted({"type": "num", "n": 1.5, "by": 2})` raises `TypeError` in
  `cardinal.accepted_by` (`EN.cardinal` of a float).
- **Stale snapshot (pre-existing).** `tests/baseline.json` no longer matches the readings on `origin/main`:
  `baseline_snapshot.py compare` prints 400 DIFF lines before any change.
- **Stale guide.** The old `GUIDE.md` named `titles.tsv` for titles; the renderer reads `name_titles.tsv`.

## 3. What changed

```
frontend/regex_based/languages/
  base.py        Language, Words, READERS (20 readers), CONTEXT_HOOKS (6), SCORE_RELATIONS
  cues.py        CUES: 30 written cue keys, each with where it is used and what goes in it
  __init__.py    registry: get, of_pair, NATIVE, native_class, guess_native, hooks; checks every language at import
  english/ hindi/ tamil/
    __init__.py  the Language object with its pair policies
    words.py     SPOKEN (Words) and WRITTEN (cue spellings)
    read.py      amount, time, date, number, ... moved line for line from the tag modules
    context.py   Hindi: ordinal agreement. Tamil: case endings, date noun, merged amounts, numeric dates, sandhi, ordinal dates
```

- `readings.canonical` is one composition with five numbered steps, shared by every language. The four language-gated
  rules became each language's `read.override`, which runs at step 3. They can move there because no earlier rule matches
  the specs they match.
- Tag modules lost their `canonical_*` functions. Their `accepted*` functions call the language readers where they need a
  base reading.
- Script ranges, digit folding, span tags (`<hi>`) and pair defaults come from the registry.
- `tables.py` gained language-keyed accessors (`currency_names`, `scale_word`, `unit_name`, `per_unit_name`). `symbol_words`,
  `month_names` and `weekdays` read their language columns from the header. The tuple loaders stay for the scorer.
- Two moves break imports for code outside the repo: `tags.ordinal.hindi_agree` is now
  `languages.hindi.context.hindi_agree`, and the `canonical_*` functions of the tag modules are gone. Nothing in the repo
  outside the renderer used them. `tests/test_attrs_v6.py` imports the new location.

## 4. Evidence that behaviour did not change

`/tmp/regex_equiv/equiv.py` (kept outside the repo) dumps everything observable, once from a checkout of `origin/main` and
once from the refactor:

- `render.render` on all 1,706 `eval/data/clean` rows and the 100 hand-written rows. Each row runs with gold labels, the
  labels forced to each of `.hi`, `.en` and `.ta`, plain words flipped, three seeded shuffles of the 16 tag types, all tags
  removed, v6 attributes added, and SCORE relabelling. The gold and `lang_en` variants also run with each of the five
  speaking styles. Each record holds the output text, the reader labels, the tokens, every fact (spec, language, text) and
  the boundary trace. `pipeline.render` also runs with partial transliteration.
- `readings.canonical` in `hi`, `en` and `ta` and `readings.accepted` for every one of the 5,023 distinct specs those renders
  produced, recording exceptions by type and message.
- `parse.parse_fact` for every one of the 7 reader kinds on 3,472 fact and other surfaces from the eval set and the legacy
  hand-written set.
- Number words 0-130 and round numbers to 10^9 in all three verbalisers, scores, fractions, Hindi agreement, the sweep, the
  baseline reading, and the list of `namespace()` keys.
- The whole dump four times: default, `RIME_SOURCE_READER=1`, `RIME_PLAIN_SHORT=0`, and `RIME_PLAIN_FIXES=0` with
  `RIME_PLAIN_SHORT=0`.

Result: 0 differences in all four settings. The dump can see a change. Between two `origin/main` settings
(`RIME_SOURCE_READER` on and off), 337 renders and 3 readings differ. Changing Tamil's `range_to` in memory changes 280
Tamil readings.

`run_all.sh` prints byte-identical output before and after. `pytest frontend eval/scoring eval/tests shared/tests` (the three plain-script checks that `run_all.sh` runs are
left out): 1 failure before and after, `span_coverage/test_checks.py`, which needs
`pynini`. The new `tests/test_languages.py` adds 12 passing tests.

## 5. What is still loose

These are listed in `docs/components/regex_new_language.md` ("Known gaps") so that a person adding a language meets them on purpose:

- The overlapping cue lists (section 2.4). Merging them is a behaviour change. It needs its own measured change and a review
  of the eval renders that move.
- `accepted*` lists in the tag modules name Hindi, English and Tamil forms one by one. They are the scorer's concern, and a
  new language needs its forms added before its replies can be scored.
- Outside the renderer: the tagger's language set (`shared/semiotic.py`), the positional script columns of `names.tsv`, the
  language check in `frontend/common/short_forms.py`, the two glued-suffix rules in `tokens.py`, and the Hindi-only fraction
  words in `parse.py`.
- The parser function names (`parse_v1`, `parse_more`, `parse_pre`) still record history. Renaming them touches every tag
  module and the frozen tests in `tests/orig/` that compare against the first library, so they were left alone.
- The two pre-existing crashes in section 2.6.
