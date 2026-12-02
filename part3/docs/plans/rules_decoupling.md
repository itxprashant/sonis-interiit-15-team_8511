# Plan: language knowledge out of Python and into the rule book

Status (30 Nov, checked against the code at `endterm`): WP0 to WP5 are built and WP7, WP8 have landed in part. The gate harness is
`frontend/experiments/decouple_check/` (the plan's `eval/experiments/decouple_gate` was not used). Built: the engine API (`E.cue`, `E.phrase`,
`language()` keys, `table(...)`, `is_native` / `script_of`; `frontend/renderer/{engine,book,scripts,numerals}.py`), the planner cue lists as
lexicons (`rules/{en,hi,ta,te}/planner.star`; `frontend/planner/cues.py` keeps only two data tables), one code reader
(`rules/*/codes.star`; `say_code_te` is gone), `rules/{hi,ta}/tables.star`, the data overlay (`frontend/data/lang/<code>/`,
`frontend/common/tests/test_data_overlay.py`), `text.star` per language, and the shared `frontend/questionnaire/{langlib,core_engine}.py`
with `langgen/cue_check.py`. Still open (WP6): `rules/common/MONEY.star:23` (an Indic script range in `currency_both`; use `is_native`),
`frontend/renderer/engine.py:95` (`_EDGE` lists the Indic blocks), `frontend/common/sanitize.py` (`\u0900-\u0bff` style ranges at lines
206, 218, 261, 263) and `frontend/common/names.py:46` (`{"latin": 0, "hi": 1, "ta": 2}`). The audit's `render.py:161` and `pipeline.py:27` are
fixed (both read `scripts` / `languages`). Not re-run here: the gates G1 to G6 and WP7's byte-identity check. Original status: proposed
2026-11-30, nothing built. Read-only inventory of the worktree `rime-fix` (branch `fix/endterm-tagger-renderer`,
HEAD `bcd3b6f7`, with the uncommitted edits other agents were making that day). Line numbers are of that working tree and
will drift while `render.py`, `plain.py`, `tokens.py`, `short_forms.py` and `verbalisers/tamil.py` are being edited.

Goal. Everything the frontend knows about one language lives in that language's rule set: the Starlark rule book
`frontend/renderer/rules/<lang>/` plus data tables. The questionnaire agent (`eval/experiments/questionnaire/langgen/`, which
already produced Telugu and Kannada) can then write and update a whole new language. Python keeps the engine, the number
core and the morphology of each language as declared primitives, as the questionnaire already treats them.

## 1. Result in numbers

The inventory (section 2) has 86 rows: 82 in hand-written files and 4 for the generated modules. Classes: (a) a word list, which becomes a lexicon; (b) a pattern or decision, which
becomes a rule or a parameterised engine hook; (c) a number core or morphology primitive, kept as declared; (d) language
agnostic, no move. Lines are source lines of the span quoted in each row (hand count, plus or minus 10 percent).

| class | hand-written Python (rows / lines) | generated modules `generated/{hi,ta,te,kn}_*.py` (lines) |
|---|---|---|
| (a) word list to lexicon | 47 / 199 | 432 (language data held in Python dicts) |
| (b) pattern or decision to rule or hook | 21 / 119 | 1,080 (helper code copied four times) |
| (c) primitive, keep | 8 / 541 | 1,366 (core data 994, code copied four times 372) |
| (d) agnostic, no move | 6 / 723 | none |
| total | 82 / 1,582 | 2,878 |

What the numbers say:

- The span renderer proper is already close to clean. The engine (`engine.py`, `book.py`, `grammar.py`, `values.py`, `expr.py`)
  has no word of any language. All written shapes and nearly all words are in the rule book. The remaining Python knowledge is
  small: 199 lines of word lists and 119 lines of decisions in hand-written files.
- The largest block of word lists is the planner: 29 rows, 83 of the 199 lines (`planner/cues.py` and `plan.py`), all
  Hindi, Tamil and English cue words in frozensets, plus a Tamil-only branch (`_duration_ta`) and two `pair == "ta-en"` branches.
- The generated modules are the biggest duplication. Per language the generator writes about 240 lines of number-core data,
  107 lines of word tables and about 300 lines of code, and the code is the same in every language (`diff` of the helper code
  of `te_functions.py` and `kn_functions.py` shows only the `MARKS` table; `hi` differs in 10 lines). Moving the code to one
  shared module and the data to `table(...)` declarations or json removes about 1,450 lines.
- Eight places already break or would break for Telugu and Kannada because they list the languages or scripts they were written for. See 2.3.

## 2. Inventory

Every place in Python that encodes knowledge of a specific language. Langs: `en hi ta te`; `bho` is Bhojpuri; `indic` means a
script range written as a literal. "Where it goes" is the target after the move.

| ID | file:lines | what it knows | langs | class | lines | where it goes |
|---|---|---|---|---|---|---|
| P01 | `planner/cues.py:10-13` | ADDRESS cue words (road, pincode, पता, முகவரி ...) | en hi ta | a | 4 | lexicon `cue_address` |
| P02 | `planner/cues.py:15-18` | BANK cue words (statement, a/c, खाता, கணக்கு ...) | en hi ta | a | 4 | lexicon `cue_bank` |
| P03 | `planner/cues.py:20-21` | MEDICAL cue words | en hi ta | a | 2 | lexicon `cue_medical` |
| P04 | `planner/cues.py:23-24` | TRAIN cue words (pnr, ट्रेन, ரயில் ...) | en hi ta | a | 2 | lexicon `cue_train` |
| P05 | `planner/cues.py:29` | RUN / race cue words (दौड़, ஓட்டம்) | en hi ta | a | 1 | lexicon `cue_run` |
| P06 | `planner/cues.py:34-35` | LEDGER cue words | en hi ta | a | 2 | lexicon `cue_ledger` |
| P07 | `planner/cues.py:37` | MONEY_WORD (a second copy of the currency words) | en hi ta | a | 1 | reuse lexicon `currency` (exact-set check) |
| P08 | `planner/cues.py:39-44` | DOC_NOUN, INSTITUTION, STEPS (English nouns) | en | a | 4 | lexicons in rules/en |
| P09 | `planner/cues.py:49-56` | PRODUCT, MEDICINE, COUNT_NOUN (device / medicine / count nouns) | en hi ta | a | 7 | lexicons `cue_product`, `cue_medicine`, `cue_count_noun` |
| P10 | `planner/cues.py:58-65` | BRAND names, MODEL_SUFFIX (Latin proper nouns) | en (all pairs) | a | 6 | lexicons in rules/en |
| P11 | `planner/cues.py:67-69` | LABEL_WORDS (section, floor, गेट ...) | en hi | a | 3 | lexicon `cue_label_word` |
| P12 | `planner/cues.py:71-72` | DUR_UNIT_H / DUR_UNIT_M (hrs, ghante, घंटे; mins) | en hi | a | 2 | lexicons `duration_hour`, `duration_minute` (multi-word capable) |
| P13 | `planner/cues.py:74-78` | NUMBER_WORDS ek do teen ..., एक दो, ஒரு இரண்டு ... | hi ta en | a | 5 | lexicon `number_word` (value n); hi has `word_number` already |
| P14 | `planner/cues.py:80-85` | MINIMUM_NOUN, DISTRICT_NOUN | en ta | a | 5 | lexicons |
| P15 | `planner/cues.py:97-98` | FUNCTION extras (aap, ji, ka ke ki, tak hai ...) | hi en | a | 2 | rows of `function_words` / lexicon `function_word` |
| P16 | `planner/cues.py:121-125` | ID_CUE (order otp pin ..., नंबर ओटीपी, எண் ஓடிபி) | en hi ta | a | 5 | lexicon `cue_id` |
| P17 | `planner/cues.py:127-131` | HEAD_COUNT nouns (people, लोग, लोगन, பேர்) | en hi bho ta | a | 5 | lexicon `cue_head_count` |
| P18 | `planner/cues.py:133` | TOTAL_WORD (कुल, total, மொத்தம்) | en hi ta | a | 1 | lexicon `cue_total` |
| P19 | `planner/cues.py:135-137` | TIME_CUE (baje, subah, बजे, காலை, மாலை ...) | en hi ta | a | 3 | lexicon `cue_time` (the clock_word / period lexicons cover part of it) |
| P20 | `planner/cues.py:139-143` | AFTER_NUMBER_UNIT (kg, lakh, लाख, கிலோ ...) | en hi ta | a | 5 | lexicon `cue_unit_after_number`; mostly derivable from `unit`, `scale_word`, `currency` |
| P21 | `planner/plan.py:111-112` | MONTHS (English short names) | en | a | 2 | lexicon `month` (exists; exact-set check) |
| P22 | `planner/plan.py:214` | CLOCK_WORDS regex (am pm baje बजे மணிக்கு மணி) | en hi ta | a | 1 | lexicons `clock_word` + `ampm` (exact-set check) |
| P23 | `planner/plan.py:219-221` | DURATION_CUE (wait, takes, लगेगा, எடுக்கும் ...) | en hi ta | a | 3 | lexicon `cue_duration` |
| P24 | `planner/plan.py:375` | RANGE_JOIN (se to till tak - से तक) | en hi | a | 1 | lexicon `range_joiner` + `range_close` (exact-set check) |
| P25 | `planner/plan.py:228,232` | `மணி`, `நேரம்`, `மணி நேரம்` literals in D7 | ta | a | 2 | multi-word row of `duration_hour` |
| P26 | `planner/plan.py:234` | words after a duration unit that make it a clock (tak se pe par ko at by until till baje onwards) | en hi | a | 1 | lexicon `after_unit_stop` |
| P27 | `planner/plan.py:235` | glued endings that make `hrs-க்கு` an `at` (க்கு கு ற்கு ku kku ko tak को तक; க்குள் excluded) | hi ta | a | 1 | lexicons `ending_at`, `ending_within` |
| P28 | `planner/plan.py:123,269` | LEDGER_SLOT, SUFFIX_WORD (Cr Entry Balance; Pro Plus Max ...) | en | a | 2 | lexicons in rules/en |
| P29 | `planner/plan.py:184` | D13 `minutes` word per language (मिनट, நிமிடம், minutes) | hi ta en | a | 1 | language term `minute_word` |
| P30 | `planner/plan.py:185-186` | D13 word / label chosen by `pair == "ta-en"` / `"hi-en"` | hi ta | b | 2 | language of the pair from the registry; label = script of the word |
| P31 | `planner/plan.py:55-56` | `_lang_of`: regex `\.(hi\|ta\|en)\b` and `pair.split` | hi ta en | b | 2 | `scripts.CODES_RE` |
| P32 | `planner/plan.py:122` | GLUED regex: Latin + Tamil / Devanagari block | hi ta | b | 1 | `scripts.ANY` |
| P33 | `planner/plan.py:248-257 (+ call at 228-229)` | `_duration_ta`: a Tamil-only branch of D7 (h:mm மணி நேரம் kept as one DATETIME span) | ta | b | 12 | decider parameter `duration_style` (per language) |
| P34 | `planner/plan.py:121` | SHORT_RE: which short forms are ambiguous (Dr St Dt min) | en | b | 1 | the `short_sense` lexicon keys of rules/en |
| P35 | `planner/cues.py:110-119` | BHOJPURI_FUNCTION loader: one named table for one language | bho | b | 10 | per-language `never_name` table, one loader |
| P36 | `planner/cues.py:88-95,101-106` | function_words.tsv loader, `stem_in` (native prefix rule) | - | d | 14 | stays; `stem_in` becomes the engine accessor |
| P37 | `planner/plan.py (D7, D12-D18 deciders, Ctx, apply_edits)` | scoring and span surgery over the cue lexicons | - | d | 330 | stays; reads cues through the accessor |
| R01 | `renderer/render.py:45,162` | sentence-end class `[.!?;:,।॥…]` and `।` in the sweep | hi (te kn: none) | a | 2 | derive from `language(full_stop=)` of every language |
| R02 | `renderer/render.py:41-44; common/reading/tokens.py:119-122` | English dotted abbreviations (cr rs no nos p.a a.m p.m sq.ft mins ...) and `_SHORT_FINAL` (govt ltd ...) | en | a | 7 | lexicons `dotted_abbr`, `unit_dot`, `abbr_final` in rules/en |
| R03 | `renderer/render.py:86,211; renderer/pipeline.py:66,101; renderer/spans.py:98` | `pair[:2]` is the matrix language; label set `HI EN TA` | hi ta | b | 5 | `languages.of_pair`; label set from the registry |
| R04 | `renderer/render.py:96-99,107; common/reading/tokens.py:59,79` | `ta_roman` / `hi_roman` kinds of glued_suffixes.tsv | hi ta | a | 5 | per-language lexicon `glued_ending` |
| R05 | `renderer/render.py:158; data/symbol_words.tsv` | symbol words, columns hi en ta only (te uses `language(symbols=)`) | hi ta en | a | 1 | `language(symbols=)` for every language; retire the table |
| R06 | `renderer/plain.py:71,109` | plain words: `lang in ("en","hi","ta")`, `lang in ("hi","ta")` for the transliterator | hi ta | b | 2 | language policy `translit` (from the registry) |
| R07 | `renderer/plain.py:55,89` | `hashtag`, `at`, `times` English words | en | a | 2 | terms of rules/en |
| R08 | `renderer/codes.py:17-19,13` | `_DIGIT`, `_CARD`, `_PLUS` tables for en / hi / ta; te has a copy (te/functions.py:62-82) | en hi ta te | b | 4 | digit / cardinal from the `numerals` module, plus from `terms` |
| R09 | `rules/te/functions.py:10-11,62-82` | Telugu letter names, plus word, `say_code_te` (a second code reader) | te | a | 23 | `letter_names` table + the shared `say_code` |
| R10 | `renderer/lexicons.py:24-25,222-231` | `measure_units.tsv` columns hard-wired en hi ta; `unit_word` special-cases en | hi ta | a | 8 | long-format table or column discovery |
| R11 | `common/reading/tables.py:87,93,100,106,127` | typed accessors with hi / ta columns (units, unit_words, per-units, scale_readings) | hi ta | a | 5 | retire the typed accessors the span renderer does not call; others take `lang` |
| R12 | `renderer/engine.py:93` | `_EDGE` block 0900-0DFF | indic | b | 1 | `scripts` (already a table) |
| R13 | `renderer/codes.py:103-250,258-300` | English readers: ussd, version, ip, handle, url, model (words: star hash dot at point version plus oh hundred W W W) | en | d | 190 | stay (read_in('en')); the words may move to `terms` later |
| R14 | `renderer/codes.py:27-100,308-366 (is_word, spell, segments, as_number, vehicle RTO codes, address_sides)` | code character loops; Indian RTO table | - | d | 150 | stay |
| R15 | `renderer/scripts.py; renderer/grammar.py:60` | Unicode blocks and the script classes | - | d | 35 | stay (facts); add a block row per new script |
| C01 | `common/short_forms.py:32` | `assert lang in (en, hi, ta)` | hi ta | b | 1 | registry codes |
| C02 | `common/short_forms.py:18-22,66` | CUES and `_FINAL` (English cue words / abbreviations that end a sentence) | en | a | 6 | lexicons `short_cue`, `abbr_final` in rules/en |
| C03 | `common/short_forms.py:59-61` | `_CONTINUES`: Hindi postpositions and Tamil particles that continue a sentence after an abbreviation dot | hi ta | a | 3 | lexicon `sentence_continuer` |
| C04 | `common/short_forms.py:80-81` | `0900-0dff` as `Indic` | indic | b | 2 | `scripts.ANY` |
| C05 | `common/names.py:20,30,45` | `_INDIC` hi + ta, table columns `devanagari` `tamil`, `idx` map | hi ta | b | 3 | `scripts.ANY`; long-format names table |
| C06 | `common/sanitize.py:38-48,80,371` | `_INDIC` knows deva + taml only: a ZWJ / ZWNJ between Telugu or Kannada letters is dropped, `_case` counts two scripts | hi ta (bug for te kn) | b | 12 | `scripts.SCRIPTS` |
| C07 | `common/sanitize.py:202-204,213,256,258` | `\u0900-\u097f\u0b80-\u0bff` ranges, `_MARK` vowel signs of Devanagari / Tamil only | hi ta (bug for te kn) | b | 6 | `scripts` + Unicode category M |
| C08 | `common/sanitize.py:128,178,182,204,252,254,426-429,436,452` | danda `।` in punctuation classes | hi | a | 9 | one `sentence_marks` set from the languages |
| C09 | `common/reading/tokens.py:64,115` | Tamil script class via `languages.get("ta")`; `।` in `split_punct` | ta hi | b | 2 | `scripts`, `sentence_marks` |
| C10 | `common/xlit_rerank.py:30,38,126,129` | `{"hi":{},"ta":{}}`, `for lang in ("hi","ta")`, Tamil punctuation switch | hi ta | b | 4 | loop over languages with `translit` |
| C11 | `renderer/pipeline.py:49-50` | `[\u0900-\u097f\u0b80-\u0bff]` (Telugu and Kannada not covered) | hi ta | b | 2 | `scripts.ANY` |
| C12 | `data/{currencies,month_names,weekdays,scale_readings,units,unit_words,amount_per_units,number_per_units,symbol_words,measure_units,names}.tsv` | one column per language (te added as the last column of five; kn has none) | hi ta te | a | data | per-language data files, or `language.star` rows (data, not lines) |
| C13 | `questionnaire/core.py:22-23,117-124,143-153,189-192` | `LANG_MODULE`, Tamil-only `_hourw` / `_halfw`, `_dp` (part of day) hi / ta branches | hi ta te | b | 24 | numerals-module API + `table("parts")` |
| F01 | `rules/hi/functions.py:6-12` | feminine ordinal forms (पहली दूसरी ... ीं) | hi | c | 7 | keep (morphology primitive); `_FEM` is a table |
| F02 | `rules/hi/functions.py:15-18` | oblique ordinal (दसवें) | hi | c | 4 | keep |
| F03 | `rules/hi/functions.py:21-26` | part-of-day word table + lookup | hi | a | 6 | `table("part_word")` |
| F04 | `rules/ta/functions.py:8-15` | attributive hour / half-hour (ஒரு மணி, நான்கரை) | ta | c | 8 | keep (verbalisers.tamil.HOUR / HALF_HOUR) |
| F05 | `rules/ta/functions.py:18-32` | part-of-day table + choice from written part / am-pm / 24 h | ta | a | 15 | `table("part_word")` + a generic `part_of_day` hook fed by `table("day_parts")` |
| F06 | `rules/ta/functions.py:41-56` | `with_ending`, `tidy` (case ending glued to the reading; sandhi) | ta | c | 16 | keep (morphology); registered as `hook("tidy")` |
| F07 | `rules/ta/functions.py:35-38` | foreign currency words from `currency_extra` | ta | d | 4 | stays (table lookup) |
| F08 | `rules/te/functions.py:9,12,15-27,30-36,55-59` | `_TE` block, `_MULT`, `scale_te`, `te_unit`, `joined_by_to` ('to') | te | b | 22 | engine: `unit_word`, `scale_word` already take `lang`; a `range_written_with` helper |
| F09 | `rules/te/functions.py:39-52` | `_COMB`, `tidy`: final scale forms combine before a Telugu word | te | c | 12 | keep (morphology); the data `T.FORMS` |
| V01 | `common/reading/verbalisers/hindi.py` | number core, ordinals, year, oblique forms | hi | c | 91 | keep |
| V02 | `common/reading/verbalisers/hindi.py:89-94` | `daypart` | hi | a | 6 | `table("day_parts")` |
| V03 | `common/reading/verbalisers/tamil.py (sandhi 178-234, number core, HOUR)` | number core, ordinals, sandhi, case endings | ta | c | 205 | keep |
| V04 | `common/reading/verbalisers/tamil.py:193-206,237-239` | `_renderer_stems` (reads ta columns of two tables), `daypart` | ta | a | 17 | `table("day_parts")`; stems from the language's lexicons |
| V05 | `common/reading/verbalisers/telugu.py, english.py` | number cores (te generated) | te en | c | 198 | keep |
| V06 | `questionnaire/generated/{hi,ta,te,kn}_core.py: lines 1-243 / 1-255 / 1-254 / 1-242 (the data dict `T`)` | number-core data of four languages held in Python files | hi ta te kn | c | 994 | keep as primitive; store as `rules/<code>/numbers.json` read by one shared core |
| V07 | `questionnaire/generated/*_core.py (code part, about 93 lines x 4)` | identical number-core code, copied per language | hi ta te kn | c | 372 | one shared `core_engine.py` (93 lines) |
| V08 | `questionnaire/generated/*_functions.py: data part (`WORDS`, `PARTS`, `MARKS`, `JOINS`, ... 107-110 lines x 4)` | a language's words as Python dicts | hi ta te kn | a | 432 | `table(...)` declarations in `rules/<code>/*.star` or json |
| V09 | `questionnaire/generated/*_functions.py: code part (`lg_*`, 205 lines x 3; Tamil 460 with its joins)` | identical helper code copied per language | hi ta te kn | b | 1080 | one shared `langlib.py` (about 205 lines + Tamil joins 255) |
| S01 | `rules/common/PLAIN.star:12` | hours-word regex `hrs?\|hours?\|ghante\|ghanta\|घंटे\|घंटा\|மணிநேரம்` | en hi ta | a | 1 | `in_lex("duration_hour", next)` |
| S02 | `rules/common/MONEY.star:23` | script regex `[஀-௿ऀ-ॿఀ-౿]` (no Kannada) | hi ta te | b | 1 | `is_native(text)` builtin from `scripts` |
| S03 | `rules/common/*.star `example(...)`` | 199 examples whose `says` carry hi / ta (never te / kn) | hi ta | a | data | per-language example files (generated for te / kn) |

Counts of the table: hand-written Python, (a) 47 rows / 199 lines, (b) 21 / 119, (c) 8 / 541, (d) 6 / 723; generated modules
(a) 432, (b) 1,080, (c) 1,366 lines (rows V06 to V09). By area, hand-written (a) lines: planner 83, renderer 53, common helpers 18,
rule-embedded Python 21, verbalisers 23, rule files 1.

### 2.1 Findings that matter more than the line counts

1. Eight places list the languages or scripts they were written for and fail, or would fail, for a new language.
   `sanitize.py:38-48,80` knows Devanagari and Tamil only, so a ZWJ or ZWNJ between two Telugu or Kannada letters is deleted
   (those scripts use them inside conjuncts), and `_case` counts two scripts when it decides a reply is shouted.
   `sanitize.py:213` lists vowel signs of the same two scripts, so a comma after a Telugu word that ends in a vowel sign gets no
   space. `pipeline.py:49-50` sends a name already written in Telugu or Kannada to the transliterator again.
   `rules/common/MONEY.star:23` has a script regex with Telugu but no Kannada. `names.py:20` and `xlit_rerank.py:30,129` know
   hi and ta only (IndicXlit itself has te and kn, `indicxlit.py:23`). The data tables carry one column per language (C12),
   and `rules/index.star` lists `en hi ta te`, so Kannada runs only from a variant root.
2. A language is registered three times: `rules/index.star`, `frontend/common/reading/rules/index.star` (the legacy regex stack,
   which `tokens.py` reads for digit zeros and script ranges) and `renderer/scripts.py`. A new script needs a row in each.
3. Telugu has two sources. `rules/te/` in the tree is the output of the Telugu rounds (`telugu_spans.py`, 148 lines of
   `language.star` with long learned `when` conditions and a hand `functions.py`). The langgen Telugu is a different build, written
   to `outputs/questionnaire/langgen/rules_te/`. Only the variant roots run the generated Kannada. The plan proves new parts on the
   variant roots and leaves open which Telugu is promoted (section 6).
4. The generated modules are mostly one program printed four times. Per language, `<code>_core.py` is 243 to 255 lines of data
   (`T`) plus about 93 lines of code, `<code>_functions.py` is 107 to 110 lines of data (`WORDS`, `PARTS`, `MARKS`, `JOINS` ...)
   plus about 205 lines of `lg_*` code; Tamil's is 460 because of its joins.
5. Lexicons the shared grammar already reads that Hindi or Tamil declare (some both) and the generated languages do not (so a new language
   silently loses the feature): `approx_word`, `bp_word`, `distance_word`, `ordinal_suffix`, `number_word`, `word_number`,
   `per_word`, `per_period`, `year_word_before`, `year_word_after`, `fy_word`, `hour_after`, `range_mid`, `range_ke`,
   `decade_suffix`, `range_joiner_glued`. Telugu declares none of them. These need questions too (5.4).
6. The planner is the one component that does not use the rule book at all. `plan(words, labels, pair)` imports `cues.py`
   and nothing else, so the book cannot reach it.

### 2.2 Language-specific code outside this plan

Listed so they are not forgotten; none is moved here.

- `frontend/fallback/{grammar,choices,prompt}.py`: per-language token grammars (`grammar.py:56-65,112-116`), `_LANGS`,
  `col = 3 if pair == "hi-en" else 5` (`choices.py:48,82-93,281,297-298`), and Hindi and Tamil few-shot examples
  (`prompt.py:50-79,212-237`), about 90 lines. A new language needs its own few-shot set for the `llm` link.
- `frontend/bridge/arrangement.py:27`: `LANGUAGES = ("hi", "ta")` (the voice system's delivery).
- The legacy regex stack `frontend/common/reading/{parse,readings,spoken_text,romaniser,rulebook,languages,rules}`: a second
  rule book for the old renderer, still read by `tokens.py`, `tables.py` and the eval generator. Recommendation: freeze it
  (no new language there) and take `tokens.py` off `languages`.
- `frontend/questionnaire/{core,spoken,written,pack}.py`: the 27 Nov pack compiler (time and amount families). Only row C13 touches
  language; it is superseded by langgen.
- The tagger's plain-word labels `HI EN TA` (`spans.py:98`, `shared/semiotic.py`): a Telugu or Kannada reply gets the pair's
  label. A tagger limit, not a frontend one.

## 3. What the rule book can express, and what to add

### 3.1 Today

A rule file can declare: `rule`, `slot`, `klass`, `untagged`, `table_lexicon`, `lexicon(name, rows)` (a list or a dict surface
to value, multi-word surfaces allowed and matched by the grammar's `lex()`), `lexicon_stems`, `reader` with ordered `case`s
(`when` / `let` / `say` / `value`, context functions `prev_in`, `next_in`, `next_starts`, `attr`, `written_text()`),
`language(...)` with the keys `name script digit_zero full_stop terms symbols untagged_fact_lang other_native_as_english
reads_codes units_as_written units_said` (several calls merge, `hi/measure.star` already adds `terms` in a second file),
`numerals(module)`, `functions(module)`, `hook("tidy", ...)`, `example`. Every `<code>/*.star` loads after `language.star`, in
file-name order, so a new topic file needs no registry change. Lexicons merge across languages in registry order, the first
language's value wins for a shared surface.

That is enough for every (a) row to be declared. It is not enough for anything to read the declarations from Python outside the
renderer: `engine.lexicon_has` exists but the planner, `short_forms.py`, `render.py` and `sanitize.py` never call it.

### 3.2 Minimal additions

| # | addition | replaces | notes |
|---|---|---|---|
| E1 | `Engine.cue(name, word, stem=False, langs=None) -> bool` | the frozensets of `cues.py`, `plan.py` | Reuses `lexicon(...)`; no new declaration. Lexicons only the planner reads are named `cue_<family>`. `stem=True` is `cues.stem_in`: a non-ASCII word matches a non-ASCII row of three or more characters that is its prefix. `stem=False` is `lexicon_has`. The book keeps `by_lang` (surface to declaring languages) beside the merged rows so `langs` can scope a lookup. The planner passes `{en, hi, ta} + {matrix language of the pair}`: today's union for hi-en and ta-en (byte identity), and a new language's rows visible only in its own pair, so romanised Telugu or Kannada rows cannot alter a Hindi reply. `Ctx.cue(lex, i, k)` keeps its shape and takes a name. |
| E2 | `Engine.phrase(name, words, i, stem=False) -> (value, n) or None` | `ctx.lo(i+1) == "மணி" and ctx.lo(i+2) == "நேரம்"`, `("மணி நேரம்",)` | Longest row first over the planner's lower-cased cores. A multi-word row such as `"மணி நேரம்": {"unit": "hour", "style": "time"}` is declared like any lexicon row; only the matcher is new. The grammar's `lex()` already matches such rows in a span. |
| E3 | new `language()` keys `translit`, `sentence_marks`, `letter_names`, `duration_style`; new term `minute_word` | `("hi","ta")` in `plain.py:71,109` and `xlit_rerank.py:129`; the danda sites; `_LETTERS`; `_duration_ta`; `plan.py:184` | Added to `book.LANGUAGE_KEYS`. Defaults: `translit` False, `sentence_marks` = `full_stop` + `.`, `duration_style` "measure". The planner reads them from `engine().languages[code]`. |
| E4 | `table(name, value)` declaration, JSON-like literal | `PARTS`, `PART_WORD`, `MARKS`, `JOINS`, `_PART` (hi, ta), `_FEM`, the generated `WORDS` dict | Readers use `table("day_parts")`; Python helpers use `engine().tables[code][name]`. This is the carrier for data that is neither a surface lexicon nor a reader. |
| E5 | numerals contract: `cardinal quantity ordinal digit` (+ optional `year`, `daypart`), with an adapter over today's modules | `_DIGIT`, `_CARD`, `_PLUS` in `codes.py`; `LANG_MODULE` in `questionnaire/core.py` | The adapter reads `HI.NUM`, `TA.DIGIT`, `T.NUM`, `EN.ONES` so the verbalisers are not edited (`tamil.py` has uncommitted changes). `plus` comes from `terms`. |
| E6 | `is_native(text)`, `script_of(text)` in the expression language; `scripts.SENTENCE_MARKS` | the script regex of `MONEY.star:23`; `sanitize.py`, `pipeline.py`, `names.py`, `tokens.py` ranges | Built from `scripts.py`, which is already one table of Unicode blocks. |
| E7 | per-language data overlay `frontend/data/lang/<code>/<table>.tsv` | a new column in 11 shared tables per language | Same key columns, one language's columns; `tables.py` and `lexicons.py` merge by key. Existing hi / ta / te columns stay readable and move when someone touches them. |
| E8 | one registry: `scripts.py` rows come from `language(script=, digit_zero=)`; `tokens.py` stops reading `common/reading/languages` | the triple registration (finding 2) | Adding Kannada then needs `rules/kn/` and one line in `index.star`. |

### 3.3 How each class lands

- (a) word lists become `lexicon(...)` lines. Planner cues go to `rules/<code>/planner.star` (new file per language), English
  abbreviations and brand names to `rules/en/planner.star` and `rules/en/text.star`, sentence continuers and glued endings to
  `rules/<code>/text.star`. The Python reader asks through E1.
- (b) decisions. The one-line ones (P30 to P32, R03, R06, R12, C01, C04 to C07, C09 to C11, S02) become registry or `scripts`
  lookups. The real decisions are P33 (`duration_style`), R08 and R09 (one code reader driven by `numerals`, `terms`,
  `letter_names`), C13 and F08. The scorer of D13 and the other planner deciders stay Python (class d): they weigh cues,
  they do not hold words.
- (c) stays: `verbalisers/{hindi,tamil,telugu,english}.py`, Hindi gender and oblique ordinals (`rules/hi/functions.py`),
  Tamil attributive hours, `with_ending` and sandhi, Telugu `tidy`. The generated number cores stay primitives, stored as data
  (json) read by one shared engine.
- Exactness. Each moved set must equal its Python original element for element (lower-casing included). A test per set
  compares the lexicon rows to a snapshot of the old frozenset taken before the move (WP0 writes the snapshot).

## 4. Work packages

Each package owns a disjoint set of files. Gates G1 to G6 are defined after the table. "Relocation" means the text of hi-en and
ta-en must not change by one byte.

| WP | does | owns (only these files) | needs | gate |
|---|---|---|---|---|
| WP0 | Gate harness, baseline additions, snapshots of the Python cue sets | new `eval/experiments/decouple_gate/**`; `outputs/decouple_check/**` | none | the harness reproduces `base.jsonl` on the unchanged tree (0 differences) |
| WP1 | Engine API: E1, E2, E3 keys, E4, E5 adapter, E6 builtins; `by_lang` in the book; docs of the new declarations | `frontend/renderer/{engine.py,book.py,expr.py}`, `frontend/renderer/tests/test_book.py`, new `tests/test_cue_api.py`, `frontend/renderer/rules/README.md` | WP0 | no behaviour change: G1 to G4 pass; new unit tests for `cue`, `phrase`, `table`, `by_lang` scoping |
| WP2 | Planner cues to rules: P01 to P29, P33 to P35, S01; planner reads cues through E1 / E2 | `frontend/planner/**` (`cues.py`, `plan.py`, `__init__.py`, README, tests), new `rules/{en,hi,ta,te}/planner.star`, `rules/common/PLAIN.star` | WP1 | G1 to G5; the set-equality test of every moved set; a test that the Tamil D7 branch is reached through `duration_style` |
| WP3 | One code reader: `say_code` takes digits, cardinals, plus and letter names from the language; Telugu's `say_code_te` retired | `frontend/renderer/codes.py`, `rules/te/functions.py`, `rules/te/language.star`, `rules/{en,hi,ta}/codes.star`, new `rules/te/codes.star`, `tests/test_codes_lang.py` | WP1 | G1 to G4; Telugu code readings identical on the te baseline (phones, PNRs, `+91`) |
| WP4 | Hindi and Tamil helper tables: part-of-day words, feminine and day-part tables to `table(...)`; `daypart` in the verbalisers is deleted last, after `tamil.py` is committed | `rules/{hi,ta}/functions.py`, `rules/{hi,ta}/{datetime,numbers,measure,money}.star`, new `rules/{hi,ta}/tables.star` | WP1 | G1 to G4 |
| WP5 | Data overlay (E7): tables read per-language files; typed `hi`/`ta` accessors retired where no caller is left | `frontend/data/*` except `glued_suffixes.tsv short_forms.tsv function_words.tsv names.tsv name_titles.tsv`; `frontend/renderer/lexicons.py`; `frontend/common/reading/tables.py`; `frontend/common/lexicon.py` | WP0 | each table loader returns the same dicts as before (snapshot test); G1 to G4 |
| WP6 | Scripts and marks (blocked until the punctuation agent has merged `render.py`, `plain.py`, `tokens.py`, `short_forms.py`): R01 to R07, R12, C01 to C11, S02 | `frontend/common/{sanitize,names,xlit_rerank,short_forms}.py`, `frontend/common/reading/tokens.py`, `frontend/renderer/{render,plain,pipeline,spans,scripts,grammar}.py`, `rules/common/MONEY.star`, new `rules/{en,hi,ta,te}/text.star`, and the five tables kept out of WP5 | WP1, punctuation merge | G1 to G4. The three behaviour fixes for Telugu and Kannada (ZWJ, vowel signs, Kannada block) go in a separate commit with their own check: hi / ta unchanged, te / kn changed only on text that contains those characters |
| WP7 | Generated languages: one shared `langlib.py` and `core_engine.py`, data as json / `table(...)`; `emit.py` writes `planner.star`, `text.star`, `tables.star`; `questionnaire/core.py` C13 | `eval/experiments/questionnaire/langgen/{emit,core,shapes,joins,marks,merge_in,core_check,heldout,realtext}.py`, `frontend/questionnaire/generated/**`, `frontend/questionnaire/{langlib,core_engine,core,spoken,written,pack}.py` | WP1 | regenerate hi, ta, te, kn from the same answers: rendered output on the held-out forms and the 400 real-text shapes byte-identical, `generated/` shrinks by more than 1,400 lines |
| WP8 | Questionnaire: round 13 questions, cue learners, probes, `cue_check` (section 5) | `eval/experiments/questionnaire/langgen/{ask,answers,spec,corpus}.py`, new `langgen/{ask_cues,cues,cue_probes,cue_check}.py`, `eval/experiments/questionnaire/inputs/lg_r13_*.jsonl`, `langgen/README.md` | WP2, WP7 (schema of the learned dict, 5.3) | G6 |
| WP9 | Docs and closeout: `rules/README.md` language-adding guide, `renderer/README.md`, `planner/README.md` table, `docs/components/frontend.md`, `docs/LOGBOOK.md`, `AGENTS.md` layout line, `docs/wrong_cases.md` if a case closes | `docs/**`, `AGENTS.md`, `frontend/*/README.md` | all | `pytest` is green except the failures that already exist on main |

Parallel from WP1 on: WP2, WP3, WP4, WP5, WP7 (disjoint files). WP6 waits for the punctuation merge. WP8 waits for the learned-dict
schema of WP7 and the lexicon names of WP2, then runs the answer jobs.

Two files are shared in spirit and split in practice. `rules/te/language.star` belongs to WP3 only (Telugu's code reader is the one
edit). New topic files (`planner.star`, `text.star`, `tables.star`) carry their own `language(terms = ...)` calls, which the book
merges, so no package edits another package's `language.star`.

### Gates

The baseline is frozen before WP1 starts. One already exists: `outputs/decouple_check/base.jsonl`, 4,941 rows with fields
`id set sha text`, code sha `3aa5e16f945c`. By set: devr/gold 1,312, val/gold 1,187, val/B_s4 1,177, bhojpuri/gold 654, test/gold
511, hw/gold 100. Its inputs are in `outputs/decouple_check/inputs/` (the B_s4 labels and items of
`/tmp/sfa/runs/fix_clean_val.*`). WP0 checks that the harness reproduces it and adds what is missing.

- G1 gold labels. `eval/data/labels_v7/{val,test,devr,hw}.jsonl` rendered with the gold labels and the same options as `base.jsonl`;
  text equal row for row, hi-en and ta-en.
- G2 `eval/data/bhojpuri/final.jsonl`, same.
- G3 clean validation with the B_s4 tagger labels (`fix_clean_val.labels_tagger.json` + `items.json`), planner on: text equal.
- G4 te and kn. Kannada has no gold, so the baseline is reference-free and fixed: the held-out designed forms (`langgen/heldout.py`
  `forms(seed=7)`, 78 forms per language), the 400 real-text shapes for Telugu (`realtext.py`; Kannada has no text), and a new set of 60
  designed replies per language that exercises each planner decision once (WP8 `cue_probes.py`, empty-cue baseline). Rendered through the
  variant roots `outputs/questionnaire/langgen/rules_{te,kn}`. Needs the answers (section 6, risk 1).
- G5 planner decisions. A second baseline `base.decisions.jsonl` with `Plan.decisions` per row (decision id, position, form, meaning,
  why, score). Moving cue words must not move a decision, even where the text would not show it.
- G6 fill (WP8 only). hi and ta stay byte-identical (G1 to G3) with te and kn rows present in the book. te and kn change on purpose:
  every changed row of G4 is listed and read; the `cue_check` report (5.5) shows no empty cue lexicon.
- G7 tests. `pytest frontend/renderer/tests frontend/planner/tests frontend/common/tests frontend/questionnaire/tests
  shared/tests/test_layering.py`, compared with the failing list recorded before the first WP (LOGBOOK 29 Nov says
  `frontend/common/tests/test_short_forms.py` and five retrieval / layering tests already fail on main).

A package merges only when its gates pass on its own branch off the frozen baseline. The book cache hash changes with every `.star`
or `.py` under `rules/`; `shared/jobs/sync.sh` rebuilds the caches before a cluster run.

## 5. Questionnaire changes

### 5.1 How it is asked today

`langgen/ask.py` writes `inputs/lg_<code>.jsonl` (round 1) and `lg_r<N>_<code>.jsonl`. Each question is one prompt with an answer
shape, asked greedily and as three samples at T = 0.8. Formats: `N` a number, `Q` a quantity, `O` an ordinal, `L` a word in the
language's script (the sheet rows, months, weekdays, scale and currency words, units, parts of the day), `W` how romanised chat
spells a word the parser must recognise, `C` a designed written form said aloud. Answers come from five open models
(Sarvam-M, Gemma-4-E4B, Qwen, Gemma-4-31B, DeepSeek-V3.2) into `outputs/questionnaire/answers/<model>/answers.jsonl`;
`answers.load` keeps usable votes (parsed, no digit, 80 percent in script). Decisions use votes only: a word needs at least two
votes and twice the runner-up, models are weighted by agreement with the others. `emit.py` writes the language. No question comes
from an eval set. The new questions keep all of this.

### 5.2 New questions, as round 13 (rounds 11 and 12 are Member C's, merged 30 Nov; this plan's rounds were first numbered 11 and 12)

New format codes: `KB` a batch of seed words translated in one prompt (answer `{"items": {"<seed>": {"script": [...], "latin": [...]}}}`),
`KL` a free-recall list (`{"words": [...]}`), `LN` a letter name, `CK` a designed code form. The duration forms are not asked again: round 12 already asks durations written like a clock (`C12` items `CD000`..`CD007`, `ask.FORMS12D`) and `duration_style` reads those answers. Seeds are the English words of the
current Python sets, so the English lexicons are the question bank and no seed comes from an eval row. A prompt carries 10 to 15
seeds; `KB` is asked for script forms and for Latin chat forms, both stored.

| item | seeds / question | asked as | decided by | lands in |
|---|---|---|---|---|
| planner cue families | ADDRESS, BANK, MEDICAL, TRAIN, RUN, LEDGER, PRODUCT, COUNT_NOUN, LABEL, DISTRICT: the English words of P01 to P14 that have a native form (about 250 seeds, 25 prompts) | `KB` script + Latin | at least 2 votes; no digit; script share 0.8; a Latin row that is a word of another language's cue set or a common word of `function_word` goes to a collision list and is dropped | `lexicon("cue_<family>", ...)` in `planner.star` |
| time cue words | "time", "timing", "sharp", "morning", ... beyond the sheet's clock and part words (P19) | `KB` | as above | `cue_time` |
| head-count nouns | people, members, voters, students, passengers, families, ... (P17, about 30) | `KB` | as above | `cue_head_count` |
| total words | total, overall, in all, grand total (P18) | `KB` | as above | `cue_total` |
| ID cue words | order, otp, pin, booking, ticket, policy, claim, token, ... (P16, about 35) | `KB` | as above | `cue_id` |
| duration cue words | wait, takes, will take, delay, total time, within (P23); verb forms included | `KB` + 3 designed sentences | as above | `cue_duration` |
| hour and minute words with multi-word and glued forms | "hours" and "minutes" after `2:30`: every written form, two-word forms (`X Y`), forms with case endings (P12, P25) | `KB`, answer rows may contain a space | forms with a space become phrase rows (E2); forms with endings are cut to a stem by the existing stem rule (`word_stems`) | `duration_hour`, `duration_minute` (`lexicon` + `lexicon_stems`) |
| duration style | round 12's designed forms (`h:mm hrs` and `h:mm hours`, 8 drawn forms said aloud, items `CD000`..`CD007`) | `C12` (round 12; no question of round 13) | style is `time` when at least 60 percent of the readings use the language's clock word and no separate hours-unit word, else `measure`; ties go to `measure` | `language(duration_style=)` |
| range closers already said by the next word | what follows "2 to 5 pm" that closes it: between, during, within, over (about 6) | `KB` | as above | `range_closed_by`; the range reader says its closer unless the next word is in `range_close`, `range_closed_by` or `clock_word` (replaces Hindi's hand `CLOSED` expression) |
| words that make `h:mm hrs` a clock | at, by, until, till, onwards, to, from (P26) | `KB` | as above | `after_unit_stop` |
| case endings that mean "at" and "within" | the endings glued to `2:30hrs` or `500`: at / to, within (P27), script and Latin | `KB` | at least 2 votes; endings only (no stem) | `ending_at`, `ending_within` |
| function words that are never names | 60 most frequent postpositions, particles, pronouns, auxiliaries, conjunctions, question words | `KL`, 3 samples per model | at least 2 models, and at least 20 occurrences in the language's real text as a lower-case token where text exists (Kannada has none: at least 3 models) | `function_word` (planner `FUNCTION`, D16 `never_name`, `names`) |
| sentence continuers | the postpositions, particles and conjunctions among the above that never start a sentence (C03) | the same `KL`, sub-list | at least 2 models | `sentence_continuer` |
| spoken titles | Dr, Mr, Mrs, Shri, Smt, Prof, Sir, Madam: spoken form and the dotted short form in the script | `L` | votes | `name_titles` overlay row, `title` lexicon |
| abbreviation rows | 50 seeds from the Hindi chat rows of `short_forms.tsv` (the expansion is given, ask the short Latin chat spelling people type) | `W` list | at least 3 models and the spelling is not a word of en / hi / ta (`roman_colliders` check); `always` only then, else `cue_or_num` | `frontend/data/lang/<code>/short_forms.tsv` |
| letter names | the 26 letters, "how a speaker names B when reading a code aloud", script | `LN` | per letter, votes; a letter left undecided leaves the code reader on Latin letter names for that code | `language(letter_names=)` |
| code policy | designed forms not yet asked: `OTP 5512`, `PNR 4521093`, `MH12 AB 1234`, `AB12`, `*121#` (round 6 asked phones only) | `C` | the digit words used by at least half decide `reads_codes`; USSD stays English unless answered natively by at least 3 models | `language(reads_codes=)` |
| symbol words | `/`, `&`, `+`, `~`, `=`, `#`, `@`, `x` standing alone between words | `L` | votes | `language(symbols=)` (retires `symbol_words.tsv`) |
| more units and currencies | the 40 units of `measure_units.tsv` (round 1 asked 12) with a plural where the language marks one; 20 more currencies than the 3 asked | `L` | votes | `frontend/data/lang/<code>/{units,currencies}.tsv` |
| the lexicons hi or ta have and te / kn lack (finding 5) | approximately, blood pressure, distance, ordinal suffix, number word, spelled small numbers, per, per year, year words, financial year, hours word, between / during, glued range joiner | `W` / `KB` | as above | the lexicon of the same name in `language.star` |

Size: about 230 prompts per language (round 1 had 393), each also at three samples. Hindi and Tamil are asked too. Their answers are
compared with the hand lists, which gives recall of the hand-written set and a sample of answer-only words for native review, the way
test 2 of the langgen pre-registration used the hand verbalisers.

### 5.3 How the answers land

`emit.py` gets one new step that takes a dict learned by `langgen/cues.py` and writes files:

```
cues.learn(code, votes, words) -> {
  "lexicons":  {"cue_head_count": {"rows": [...], "stems": {...}}, ...},     # planner.star, text.star
  "terms":     {"minute_word": "..."},
  "language":  {"duration_style": "time", "letter_names": {...}, "translit": False, "sentence_marks": "."},
  "tables":    {"day_parts": {...}, "marks": {...}},                        # tables.star
  "data_rows": {"short_forms": [...], "units": [...], "currencies": [...]},  # frontend/data/lang/<code>/*.tsv
  "report":    {"empty": [...], "collisions": [...], "votes": {...}},
}
```

- `generated/<code>_core.py`: the number-core data moves to json, the 93 lines of code are written once.
- `generated/<code>_functions.py`: data only (or `rules/<code>/data.json`); `lg_*` code in `langlib.py`.
- `rules/<code>/language.star`: identity, terms, the lexicons of rounds 1 to 10, as now.
- `rules/<code>/planner.star` (new): every `cue_*` lexicon, `duration_hour`, `duration_minute`, `after_unit_stop`, `ending_at`,
  `ending_within`, `function_word`, and `language(terms = {"minute_word": ...}, duration_style = ...)`.
- `rules/<code>/text.star` (new): `sentence_continuer`, `glued_ending`, `language(translit=, sentence_marks=, letter_names=)`.
- `rules/<code>/tables.star` (new): `table("day_parts", ...)`, `table("marks", ...)`, `table("joins", ...)`.
- Every learned row carries its provenance in a comment (models, votes, round), as `rules/hi/questionnaire.star` does.

### 5.4 Regenerating Telugu and Kannada to prove the new parts are filled

1. `python -m eval.experiments.questionnaire.langgen.ask --langs hi,ta,te,kn --round 13` (rounds 11 and 12 are Member C's; round 12 must be answered too, its `CD` items give `duration_style`).
2. Answers: OpenRouter for Gemma-4-31B and DeepSeek-V3.2 (`openrouter_gen.py`), the cluster for Sarvam-M, Gemma-4-E4B and Qwen
   (`job.py`, `docs/cluster.md`: debug-queue smoke first, sandbox `workdir/member_a/` only). Rounds 1 to 10 must already be in
   `outputs/questionnaire/answers/`.
3. `python -m eval.experiments.questionnaire.langgen.emit --lang te` and `--lang kn`.
4. `python -m eval.experiments.questionnaire.langgen.cue_check --langs hi,ta,te,kn` (new, WP8): one table of rows per lexicon,
   per `language()` key and per `table()` for the four languages; fails when a lexicon that both hi and ta fill is empty in te or
   kn; prints, for hi and ta, the recall of the hand list.
5. `RIME_RENDERER_RULES=outputs/questionnaire/langgen/rules_kn python -m eval.experiments.questionnaire.langgen.cue_probes --lang kn`
   (and `te`): the designed replies, a positive and a negative per decision. Pass: D13 (`Dr` with a ledger word and with a
   name), D12 (`5k` with the run word and with a steps word), D7 (`1:10` with the hour word), D17 (`12000` with a head-count noun
   and with an ID cue), D18 (`2.45` with a time cue) fire on the positives and stay silent on the negatives, in both languages.
6. Relocation gate once more (G1 to G3): hi and ta unchanged with te and kn rows in the book.
7. `heldout.py` and `realtext.py` as before, 100 percent and 0 flagged.

## 6. Risks

1. The answers are not in this checkout. `outputs/questionnaire/` does not exist in `rime` or `rime-fix`. Rebuilding te and kn
   (G4, section 5.4) needs the five models' answers for rounds 1 to 10 synced in. Without them WP7 can compare only the committed
   generated modules, and Kannada cannot be rebuilt at all.
2. Cue lists from weak models decide planner behaviour. A wrong head-count noun turns an ID into a cardinal (D17); a wrong ID cue
   blocks it. Mitigation: the vote thresholds, the collision list, the designed positive and negative probes, and a native read of
   the answer-only words before any promotion. The same cue words are never taken from eval rows.
3. Union semantics hide a regression. Today the planner treats Hindi cue words as cues in a Tamil reply and the other way round.
   Keeping that (E1 `langs`) is what makes the move byte-identical, and it is probably not what anyone wants. Decide after the
   move, as its own measured change.
4. Telugu has two sources (finding 3). Decide whether `rules/te/` in the tree is replaced by the langgen build, kept, or
   used only as the baseline. The plan does not need the decision but WP3 touches `rules/te/`.
5. Parallel edits. `render.py`, `plain.py`, `tokens.py` and `short_forms.py` are being edited for punctuation, and `verbalisers/tamil.py`
   has uncommitted changes. WP6 waits; WP4 leaves `daypart` in the verbalisers until `tamil.py` is committed; E5 is an adapter so no
   verbaliser is edited.
6. Byte identity versus real fixes. Three fixes (ZWJ, vowel signs, Kannada block) change te and kn output. They stay out of the relocation commits.
7. Stem semantics. `stem_in` matches a native word that starts with a row of three or more characters; `lexicon_stems` matches any
   word that starts with the stem. The set-equality tests must cover both, and rows of one or two characters (`ரூ`, `रु`) are used
   exact-only today.
8. Cluster. The book caches are shipped by `sync.sh`; a new `.star` file or a changed hash needs a rebuild before a job
   (LOGBOOK 29 Nov: jobs stopped in preflight on a fresh copy).
9. OpenRouter prompts leave the machine. Rounds 1 to 10 already used it with designed forms only. Round 13 does the same; per
   `AGENTS.md` it needs an explicit go from Member A before the run. Answers must come from open models and be recorded (checkpoint,
   prompt, settings, size) for the manifest.
10. Call-site churn. `plan.py` reads the cue sets 50 times (`C.NAME`, 8 of them through `ctx.cue`); keeping `ctx.cue`'s signature and
    making the set a name keeps the diff to one token per call.

## 7. Order of work

1. WP0. Verify the harness against `base.jsonl`, add `base.decisions.jsonl`, the cue-set snapshots, the te / kn probe baseline
   (needs the answers), record the failing-test list. Nothing else starts before this.
2. WP1 alone: it is small and everything reads it. Merge when G1 to G5 pass and the new unit tests exist.
3. In parallel: WP2 (the largest block of word lists), WP3, WP4, WP5, WP7. Each merges on its own gates.
4. WP6 after the punctuation work has merged. The three Telugu / Kannada fixes follow as a labelled commit.
5. WP8: write the questions and learners while WP7 lands, run the answer jobs, emit te and kn, run 5.4.
6. WP9 closes: a "how to add a language" section of `rules/README.md` (folder, index line, `language()`, the five `.star` files,
   the questionnaire round), LOGBOOK entry, `AGENTS.md` Layout line for `frontend/renderer/rules/<code>/`.

After step 6 a new language is the folder `rules/<code>/`, one line in `index.star`, the answers of the questionnaire, and
`emit`. The Python that still names a language is the number core and the morphology of that language.

## 8. WP1 API as built

Built 2026-11-30 on the worktree. Pure additions: no caller is switched; the gate shows 0 differences. Files: `renderer/book.py`
(`FORMAT_VERSION` 3, so every cached book rebuilds once), `renderer/engine.py`, `renderer/scripts.py`, new `renderer/numerals.py` (the
E5 adapter needed a home; `engine.py` imports it lazily), `renderer/tests/test_engine_api.py` (41 tests), `rules/README.md`. WP0 added
`check.py` modes `snapshot-decisions` / `compare-decisions` (G5) and `snapshot-tests` / `compare-tests` (G7), and the baselines
`outputs/decouple_check/base.decisions.jsonl` (4,941 rows, 302 with a decision) and `base.failing_tests.txt` (empty: the tree had 0 failures).
`E = engine()` throughout; `langs` is any iterable of language codes.

**E1 `E.cue(name, word, stem=False, langs=None) -> bool`.** `word` is a lower-cased core (it is lower-cased again; `_cs` lexicons stay
exact). True when `word` is a row of lexicon `name` (any `lexicon(...)` / `lexicon_stems(...)` of any `.star`) or starts with a declared stem. With
`langs=None` this is exactly `lexicon_has`. With `langs`, only rows that a rule file of one of those languages declares count; a surface two
languages declare is visible to both; rows that come from `table_lexicon` data tables, and surfaces a table also lists, are always visible. `stem=True` adds
`cues.stem_in`: a non-ASCII word also matches a non-ASCII row of 3 or more characters (no space in it) that begins it; rows of 1 to 2 characters
stay exact-only; a Latin word never matches by prefix. A test compares it with `cues.stem_in` on a real planner set.
`E.cue_langs(pair) -> frozenset`: `{en, hi, ta, matrix language of pair}`: pass this from the planner to keep today's union byte for byte while a new
language's rows show only in its own pair. The book keeps `lexicons[name]["by_lang"]` (surface to declaring languages) and `["stems_by_lang"]`.

```python
E.cue("cue_address", "पता", langs=E.cue_langs("ta-en"))         # Hindi words still count in a Tamil reply
E.cue("duration_hour", "घंटों", stem=True)
```

**E2 `E.phrase(name, words, i=0, stem=False, langs=None) -> (value, n) | None`.** Longest row of `name` that starts at `words[i]`; `words` are
lower-cased cores, `n` the words covered, `value` the row's value (`{"word": surface}` for a list lexicon). Rows are declared as usual, a space
inside the surface makes a phrase: `lexicon("duration_hour", {"மணி நேரம்": {"style": "time"}, "மணி": {}})`. `stem=True` applies the `cue` prefix rule to each
word of the row; a declared stem matches one word. Replaces `ctx.lo(i+1) == "மணி" and ctx.lo(i+2) == "நேரம்"`.

**E3 new `language()` keys** (merged across files like the others): `translit` (bool, default False), `sentence_marks` (string, default `full_stop + "."`),
`letter_names` (dict letter to word, default `{}`), `duration_style` (`"measure"` default, or `"time"`; other values are a RuleError). Read them with
`E.policy(code, key)` (applies the default; `E.languages[code]` holds only what is declared). `E.sentence_marks()` is the union over languages (today `".।"`).
`minute_word` (or any term) is an ordinary entry of `language(terms = {"minute_word": "मिनट"})`: `E.term(code, "minute_word")` (KeyError if absent), in a
reader `term("minute_word")`.

**E4 `table(name, value)`** in a `<code>/*.star`: JSON-like data (dicts with string keys, lists, strings, numbers, bools, None; anything else or an int key is a
RuleError), once per language and name. Python: `E.table(code, name)` (KeyError, or the `default` argument), `E.tables[code]`. Readers: `table("parts")` and
`table_get("parts", key, default=None)`.

```python
table("day_parts", {"morning": "सुबह", "slots": [[5, "morning"], [12, "noon"]]})
```

**E5 `E.numerals(code)`** returns `Numerals` (new `frontend/renderer/numerals.py`) over the module named by `numerals("...")`, with no verbaliser edited:
`.cardinal(n)`, `.quantity(v)`, `.ordinal(n)`, `.digits(s)`, `.point_digits(v)`, `.year(y)`, `.daypart(...)` (a missing one is None, `.has("year")` tells), `.digit(d)`
(the single-digit word: reads `DIGIT`, `NUM` or `ONES` of the module, equal to `codes._DIGIT`), `.plus` (the language's `plus` term). A language without `numerals(...)` raises KeyError.

**E6 builtins** in expressions (and `scripts.py`): `is_native(text, code=None)` true when `text` has a character of any known Indian script (or of `code`'s);
`script_of(text)` the language code of the first character in a known block (`hi ta te kn bn ml gu`), `"en"` when only Latin letters, else None.
`MONEY.star:23` becomes `is_native(core)`.

**E8 registry** (`scripts.py`): `registry() -> {code: Lang}` in `index.star` order from the rule book, `Lang` has `code name block digit_zero full_stop sentence_marks translit native`;
`of_pair("hi-en") -> "hi"`; `label_set(pair=None)` (upper-case labels of a pair, or of every language); `sentence_marks()`; `disagreements()` lists where the static
`SCRIPTS` rows and the rule book differ (empty today; a test keeps it so). `SCRIPTS`, `ANY`, `NATIVE`, `block_of` are unchanged, so no regex changed; a new language
needs its row in `SCRIPTS` (kn, bn, ml, gu are there) and `disagreements()` says when it is missing. E7 (data overlay) is WP5, not built here.

**Gate results.** compare 0 differences of 4,941 rows; decisions 0 differences of 4,941; `pytest -q -p no:cacheprovider frontend shared --ignore=frontend/renderer/tests/test_xlit_modes.py`:
1052 passed, 65 skipped, 1 xfailed, 0 failures (before WP1: 1011 passed, same skips).
