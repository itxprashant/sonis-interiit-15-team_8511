# Questionnaire → rulebook: the pipeline that writes regex rules from answers (architecture, 28 Nov 2026)

This is the architecture as it stands after the Telugu rounds 1-8 on branch `member_c-questionnaire-rulebook`. It covers
how questions are built, answered, checked and turned into the rulebook's regex cues, tables, readers and hooks, and how
the result is gated and evaluated. Results and the history of each decision are in
`docs/research/questionnaire_rulebook_bridge.md`; the original plan is `docs/plans/questionnaire_renderer.md`.

**What it is for.** A language's rules are knowledge: which words mark a time or an amount, how numbers are said, in
which order a date is read. The pipeline gets that knowledge by asking language models concrete questions, keeps only
what the answers agree on, and writes it into the rulebook (Member A's `refactor/regex-rulebook`). It has two uses:
**extend** a language that has hand rules (Hindi, Tamil: missing spellings, unread words, readers), and **build** a
language that has none (Telugu, rounds 1-7, no gold data, no native speaker in the loop yet).

**What it is not.** The rulebook engine and its shared parse rules are not generated; the pipeline writes the
language-specific parts (vocabulary, tables, readers, policies, hooks) through the extension points the rulebook declares.
It is not the trained part of the system either: the tagger stays the learned contribution (PS §4.6).

---

## 1. The pipeline at a glance

```
                ┌────────────────────────────── 0  SOURCES ─────────────────────────────────┐
                │ designed probes · decision sheet · number lists · corpus forms (study)     │
                │ real text (Naamapadam te) · labelled replies (forms with no Hindi / Tamil)  │
                └───────────────────────────────────┬────────────────────────────────────────┘
                                                    ▼
      ┌──────────────────────────── 1  QUESTION BUILDER ─────────────────────────────┐
      │ lexical · number · instance (probe / real form / class) · proposal ·          │◄────────┐
      │ follow-up (residual, gap) · evaluation-only                                    │         │
      │ telugu.py · telugu_classes.py · loop.py · rulebook_gaps.py · prompts.py        │         │
      └───────────────────────────────────┬──────────────────────────────────────────┘         │
                                          ▼  question records (inputs/*.jsonl, committed)       │
      ┌──────────────────────────── 2  ANSWERING (the cluster GPUs) ──────────────────────┐         │
      │ 3 models (Sarvam-M, Gemma-4-E4B, Qwen3.8-27B) × greedy + 3 samples (T = 0.8)  │         │
      │ campaign.py submit / poll / pull → job.py answer → vLLM                        │         │
      └───────────────────────────────────┬──────────────────────────────────────────┘         │
                                          ▼  answers/<model>/answers.jsonl                      │
      ┌──────────────────────────── 3  CHECKS (answers.py) ──────────────────────────┐         │
      │ parsed · kind_ok · fact_ok · digits_ok · aligned · script_ok · 2 of 3 samples │         │
      └───────────┬───────────────────────────────────────────────┬──────────────────┘         │
                  ▼ approved answers                               ▼ meaning-agreed answers       │
      ┌──── 4a  CASE LEARNER ─────────┐            ┌──── 4b  EVIDENCE LAYER ──────────┐          │
      │ one vote per written form;     │            │ one vote per form per decision;    │          │
      │ decision list over value-only  │            │ decided at ≥ 2 forms and 2 : 1     │          │
      │ conditions (spoken.py, pack.py)│            │ (telugu_realtext.py, _classes.py) │          │
      └───────────┬───────────────────┘            └───────────┬──────────────────────┘          │
                  ▼                                            ▼                                  │
      ┌──────────────────────────────── 5  COMPILERS ────────────────────────────────┐          │
      │ 5a written forms → recognisers → regex          (frontend/questionnaire)      │          │
      │ 5b written words → roles → cue lists, scale / currency words                   │          │
      │ 5c number answers → number core (verbalisers/telugu.py)        (telugu_build)  │          │
      │ 5d readings → shapes → reader templates (+ shared envelopes, merges, compose)  │          │
      │ 5e lexical answers → table columns (months, weekdays, units, currencies …)     │          │
      └───────────────────────────────────┬──────────────────────────────────────────┘          │
                                          ▼                                                      │
      ┌──────────────────────────── 6  EMITTER (telugu_rules.py, rulebook_readers.py) ┐          │
      │ rules/<lang>/*.star · context.py · functions.py · verbalisers/<lang>.py ·       │          │
      │ frontend/data/*.tsv — every generated line carries its evidence count           │          │
      └───────────────────────────────────┬──────────────────────────────────────────┘          │
                                          ▼                                                      │
      ┌──────────────────────────── 7  RULEBOOK ENGINE (unchanged) ──────────────────┐          │
      │ shared parse rules + <<cue:…>> / <<scale:…>> macros → regex at load time        │          │
      │ routing · parse · readers (cases) · hooks · tables · English fallback           │          │
      └───────────────────────────────────┬──────────────────────────────────────────┘          │
                                          ▼  renders                                             │
      ┌──────────────────────────── 8  GATES AND EVALUATION ─────────────────────────┐          │
      │ parity (hi / ta / en byte-identical) · tests · dev split · held-out split ·     │─residual─┘
      │ reference-free checks · silver reference (evaluation only) · native review sheet│
      └────────────────────────────────────────────────────────────────────────────────┘
```

Read it top to bottom for one round; the arrow back from 8 to 1 is the loop: the rules' failures on unlabelled text
become the next round's questions.

---

## 2. The parts

### 0. Sources

| Source | Used for | Where |
|---|---|---|
| Designed probes (times, amounts: `5:45 pm`, `₹2.5 lakh` …) | instance questions with known meaning; checks | `probes.py` |
| Decision sheet (23 lexical rows: decimal point, percent, currency words, clock word, lakh …) | lexical questions; the language's `words` | `sheet.py`; Member A's full sheet in `docs/components/regex_new_language.md` |
| Number lists (0-100, 29 composites, x.5 quantities) | the number core | `telugu.py` |
| Study corpus forms (Hindi / Tamil replies) | gap finder, cue coverage | `outputs/questionnaire/corpus_surfaces.jsonl` |
| Real text: Naamapadam te (CC0 news, 54,022 forms with a digit and Telugu script) | instance questions from real usage; dev and held-out sets | `telugu_naamapadam_forms.jsonl` |
| Labelled replies (`eval/data/clean`, `handwritten`): forms with no Hindi / Tamil | dates, years, ranges, phones, codes, e-mail questions and held-out sets | `telugu_classes.forms()` |

Every source of forms is split by frequency rank into an **asked half** and a **held-out half** before any question is
written; the held-out half is never asked (section 8).

### 1. Question builder

Turns sources into **question records** (`set, fmt, family, item, surface, prompt`), written to `inputs/*.jsonl` and
committed (a cluster job runs a committed snapshot). `telugu.records()` adds one greedy and one 3-sample entry per question.

| Kind | Example | What the answer gives | Built by |
|---|---|---|---|
| lexical | "In Telugu, what is the name of the month November …?" `{"answer", "alternatives"}` | a word for a table or the sheet | `sheet.py`, `telugu_classes.LEXICAL`, unit rows |
| number | "How is the number 1,250 said aloud in Telugu?" | the number core | `telugu.py` |
| instance, probe | "`5:45 pm` … say it aloud (written-only)" with a schema (kind, value, scale, currency, spoken) | meaning + reading of a known shape | `prompts.instance` (formats I0-I5) |
| instance, real form | "`1264 కోట్ల రూపాయల` … may be money or something else (a count …)" | meaning, kind, reading of real usage | `telugu.round3 / round4` |
| instance, class | "`15 Nov`, which is a date … in Telugu script, English parts in Telugu script" | reading of a date / range / code … | `telugu_classes.build / build7` |
| proposal | "which written forms do Telugu-English replies use for times?" | candidate forms (round 2: mostly Latin, little use) | `telugu.py` |
| follow-up: residual | forms of the asked half the current rules hand to English or read wrongly | the missing knowledge | `telugu.round4`, `telugu_classes.build7` |
| follow-up: gap | words the renderer leaves unread in corpus forms (render traces) | spellings, scale words | `rulebook_gaps.py find` |
| follow-up: loop (hi / ta study) | residual, choice, exception, audit, declined shapes, native seeds | the agentic loop v1-v3 | `loop.py` |
| evaluation only | held-out forms read once by each model | a silver reference, never a rule | `telugu_classes.build8` |

Prompt rules that matter: **concrete instances, not templates** (template questions were 0-62% precise against 80-97%
for instances); **written-only** wording (read only what the form shows); **kind-neutral** wording for forms selected by
keyword (a form picked by `లక్షల` may be a head-count); a **JSON schema** so the meaning can be checked.

### 2. Answering

`frontend/experiments/retrieval_research/campaign.py` submits a committed snapshot to the cluster (`debug` queue, 25 min wall),
polls, pulls and accounts GPU time in `outputs/questionnaire/campaign.json`; `job.py answer --model M --only SET` runs vLLM
(`vllm_gen.py`), greedy plus 3 samples at T = 0.8. Each model's answers are merged by key into
`outputs/questionnaire/answers/<model>/answers.jsonl` (`{key, texts}`; `|s` keys hold the samples). Three models of
different strength are used on purpose: agreement between them is the main signal when there is no gold.

### 3. Checks (`answers.check`)

Every instance answer is checked against its written form without any reference:

| Check | Passes when |
|---|---|
| `parsed` | the JSON parses and has a reading |
| `kind_ok` | the stated kind is the asked one (money, time …) |
| `fact_ok` | the stated meaning normalises (hour 0-23, a decimal amount, a known scale …) |
| `digits_ok` | every number in the written form maps to a field of the meaning by value |
| `aligned` | the reading can be built from number words of the meaning, copies and literals, with no unexplained number word (judged with the language's number core) |
| `script_ok` | ≥ 80% of the reading's letters are in the language's script |
| self-consistency | the reading equals ≥ 2 of the 3 samples |

**Approved** = all of these. **Meaning-agreed** (the evidence layer's input) = parsed, kind, fact, digits and script,
with two models stating the same meaning for the form; the reading need not align. The split matters: `aligned` depends
on the number core, so real-text readings that use forms the core lacks were rejected; meaning-agreed answers can still
teach the core those forms.

### 4a. Case learner (approved answers → reader cases)

`spoken.learn_cases`, called by `Pack.build`: for each family a **decision list** of (condition, template) cases.
Templates come from aligning each reading to the meaning (`card(h) గంటలు`, `card(v) కోట్ల రూపాయలు`); conditions are
predicates over the value (`m == 0`, `m in (15, 30, 45)`, `scale == "crore"`, `ap == "pm"` and conjunctions); a case is
kept when its template reproduces ≥ 70% of the answers its condition selects and at least 2 of them. Two rules added in
round 3 for the rulebook path:

* **one vote per written form**: a reading counts once, and only when ≥ 2 models give it for that form (otherwise one
  model's variants split every case);
* **value-only conditions** (`Pack.build(written_tests=False)`): a rulebook reader sees the value, not the written words,
  so a case may not test them (such cases were dropped at emission and took their answers with them).

Each case carries an **envelope**: the categories (am / pm, minute class, 12- / 24-hour, scale, currency) its answers
covered; the emitted condition includes it, so a case is not applied outside what was seen.

### 4b. Evidence layer (meaning-agreed answers → decisions)

`telugu_realtext.evidence` (rounds 1-4 answers) and `telugu_classes.evidence` (rounds 6-7): every open choice is a **vote**,
one per written form, and is **decided** when the winner has ≥ 2 forms and at least twice the runner-up (`decided()`).

| Decision kind | Examples (Telugu) | Votes |
|---|---|---|
| a word form the core lacks | crore before another word కోట్ల, at the end కోట్లు | 74 / 93, 28 / 39 |
| a structural choice | count before a scale combines (నాలుగు వందల కోట్లు) | 56 : 3 |
| | a written rupee word is said back as written (the sheet's M6) | 46 : 17 |
| | the rupee word after the number when none is written (₹500) | 110 : 36 |
| | am / pm after the numbers | 30 : 6 |
| | day then month; year as one number | 14 : 3; 7 : 1 |
| | codes read with Telugu digit words | 19 : 6 (written as `reads_codes`; the engine still reads codes in English, §7) |
| a reading shape | `D M`, `PV శాతం`, `A నుండి B U`, `D నుండి TD M వరకు` | §5d |
| a derived word | the currency stem = common prefix of the agreed rupee words (రూపాయ) | — |

This is where the **decision sheet's structural rows** now get answered for a language without a native: not by asking
"does Telugu say X?" but by counting what the answers do. Two refinements: only readings the rules can produce vote
(an English ordinal in Telugu script does not vote between a Telugu ordinal and a cardinal; a reading with English
numbers does not vote on the unit word), and where a vote is carried by one model's habit, it is split by a condition the
rule can test (the amount-range closer: by the written connector, "to" or a dash).

### 5. Compilers

**5a. Written forms → regex** (`frontend/questionnaire/written.py`, used for standalone packs and as a check). An answer
`7:30 baje` with meaning `{h: 7, m: 30}` is split into pieces (`num 7 · punct : · num 30 · word baje`); numbers become
slots by value (`7` → `{h}`); answers with the same skeleton form a **recogniser** (`{h} : {m} @c1`); words at the same
positions form **tables** whose words get values when their answers agree (`pm → ap = pm`; ≥ 3 answers, ≥ 75%, lift ≥ 1.25;
a consistency pass drops words whose answers disagree); `compile_regex` writes
`(?P<g0>\d{1,2})\s*(?P<g1>:)\s*(?P<g2>\d{2})\s*(?P<g3>baje|बजे|pm)`. A **faithful filter** keeps an answer only if its
own recogniser reads it back to the same meaning. Packs export as JSON (`pack.to_json`).

**5b. Written words → rulebook vocabulary** (`rulebook_cues.py`, `rulebook_gaps.py apply`, `telugu_round2_apply.py`). A
Telugu-script (or misspelt Latin) word in an approved written form gets a **role from the meaning**: in a time → clock
word; in an amount whose scale the digits do not show → scale word, but **only the word right after the digits** (a scale
multiplies the number it stands next to; round 3 caught a noun, పరిహారం "compensation", that would have become a lakh
word); a word sharing the agreed rupee stem in an amount with a currency → currency word. A word needs ≥ 2 forms; words
already known are skipped. Output: `cue(...)` lists in `rules/<lang>/*.star`, rows of `native_cue_words.tsv`,
`scale_words.tsv`.

**5c. Number core** (`telugu_build.py` → `verbalisers/telugu.py`). Majority answers for 0-100; three repairs that need no
reference (the tens word must also begin 51-59 and end 250, may not be a 0-19 word, each decade differs; a direct answer
beats a derived one for a scale's base form; the x.5 idiom learned as a suffix, న్నర, from the answers that used it);
scale forms by count (one / many) and position (final / combining); round 5 adds forms only real text showed (crore) and
`MULT_COMB` (a count before a scale combines). The module exposes `cardinal(n, followed)`, `quantity`, `digits`,
`ordinal` to every reader (the ordinal ending is learned the same way: ు → వ from date readings and the sheet's
ఐదవ; a cardinal with another ending stays a cardinal).

**5d. Readings → reader templates** (`telugu_classes.shape / slots_of / template`). The spoken counterpart of 5a: in
each approved reading, the slots the meaning explains are found (the day as the core's cardinal, the month as any agreed
month word, the year as a cardinal or as pairs, range values, a unit word, a currency word; a separate label for the
combining form), every other word stays a literal: `పదిహేను నవంబర్` for `15 Nov` → `(D, M)`. Shapes are voted one per
form; the winner becomes a template (`{cardinal(d)} {month_name(mo)}`). Three generalisations, each a stated rule:

* **shared envelopes**: cases with the same template share their envelope (the quarter-hour case had only seen hours ≤ 12;
  the same template read 18:20, so 16:30 is read too);
* **optional closing word**: shapes that differ only by the language's range-closing word (వరకు) vote together; the
  template keeps it when most of them say it;
* **composition**: am / pm with minutes = the clock reading + the am / pm word the whole-hour cases learned (allowed
  because the answers put it after the numbers, 30 : 6).

**5e. Lexicon → tables** (`telugu_rules.sheet_answers`, `telugu_classes.table_column`). A word is agreed when ≥ 2 models
give it as their answer; cue alternatives need ≥ 2 models offering them (one model's alternative gave "silence" for
night). Agreed words fill a new language column of the shared tables: `month_names`, `weekdays`, `scale_readings`,
`currencies` (`te_major`, `te_minor`), `units` and `unit_words` (`te`, `te_plural`). A row without agreement gets the
English word, a counted, declared gap (it also prevents a missing column from crashing the reader).

### 6. Emitter

`telugu_rules.py` (with `rulebook_readers.emit_reader` and `telugu_classes.compile_extra`) writes the language folder.
Every generated case carries a comment with its evidence (`# from 38 answers, e.g. …`, `# round 6: … (3 forms)`); a
reader's last case hands anything uncovered to English (`reader_of('en', …)`), so a gap degrades to an English reading,
not an error.

| File | What the pipeline writes into it |
|---|---|
| `rules/te/language.star` | script, digit zero (Unicode facts); `words` (decimal point, percent, range word నుండి, currency words …); policies `keeps_written_currency`, `reads_codes` (and `glues_case_endings`, set by hand in round 1); `numerals(...)`, `functions(...)`, `hook("fact_in_context", …)` |
| `rules/te/DATETIME.star` | cues `clock_word`, `night_word`, `date_noun`; readers `clock`, `time` (learned cases, minutes below ten, composed am / pm), `date`, `date_month_year`, `date_day_range`, `date_special` (years, financial years) |
| `rules/te/MONEY.star` | cues `currency_tail`, `paise_word`, `currency_stem`; reader `amount` (crore / lakh cases, foreign amounts, the default rupee case) |
| `rules/te/CARDINAL.star`, `MEASURE.star`, `ID.star` | `number` (core cardinals, quantities), `percent`, `identifier` (Telugu digit words) |
| `rules/te/ORDINAL.star`, `FRACTION.star` | `ordinal`, `ordinal_before_noun` (the core's `ordinal`: agreed words, else the learned ending on the last word); `fraction` (only the fraction words two models agree on) |
| `rules/te/PLAIN.star` | every reader the questionnaire has not covered → English (the declared gaps) |
| `rules/te/context.py` | the hook: a final scale form takes its combining form before a following word (5 లక్షల మంది); an amount's rupee word is dropped when a written one follows (said once, as written); a day written as an ordinal (2nd March) is said as one; an amount range written with "to" ends with వరకు; a number before a scale word with a glued ending (8.4 కోట్లతో) is read as written, not as rupees and paise; a decimal before the clock word is hours, not a date; the combining form before a unit inside a reading (500 ml); `after_routing`: a Latin-written unit word after a Telugu number fact is said with the table's Telugu word (10-12 days), phone numbers and codes with Telugu digit words (+91 with the sheet's plus word) |
| `rules/te/functions.py` | `spell_code_telugu` |
| `verbalisers/telugu.py` | the number core (5c) |
| `frontend/data/*.tsv` | `scale_words` rows (కోట్ల, లక్షలు, వేల …), `native_cue_words` rows, language columns (5e) |
| `rules/index.star` | the language registered |

For Hindi and Tamil the same emitter writes **additions** (cue spellings, scale rows) and optionally answer-written
readers (`rulebook_readers.make_variant`, e.g. a `clock` reader that the hand `time` reader composes).

### 7. The rulebook engine (unchanged) and where "regex generation" happens

At load, the rulebook evaluates the Starlark files; parse rules shared by all languages (`rules/common/*.star`, hand
written) contain **macros** that the generated vocabulary fills:

```
rule:    (\d{1,2})(?:[:.](\d{2}))?\s*(<<cue:clock_word:latin>>|hrs\.?|hours)?
loaded:  (\d{1,2})(?:[:.](\d{2}))?\s*(o'?clock|baje|bje|bajhe|baj|bajey|hrs\.?|hours)?
```

`<<cue:KEY>>` becomes the alternation of every language's entries for the key (`:latin` keeps the Latin-script ones);
`<<scale:amount>>` is built from `scale_words.tsv`; month surfaces from `month_names.tsv`; `currency_stem` entries are
matched as prefixes (any case ending). So for the rulebook the pipeline generates **the vocabulary inside the regexes and
the tables they read**, not the regex structure (digits, separators, order), which stays shared and hand-checked. Section
5a is the path that generates whole regexes, used for languages or shapes no shared rule covers yet.

At render time: tagger labels → `route.to_reader_labels` (the longest run a reader parses becomes one fact; a number
followed by a written currency word becomes a bare number and the word stays) → `parse.parse_fact` (a spec:
`{type: date, d: 15, mo: 11}`) → the language's reader (first matching case) → hooks (`fact_in_context`, `tidy`) → text.
Engine policies stay engine policies: codes and phone numbers are labelled without a language and read in English for
every language (`identifier.canonical`); the Telugu answers prefer Telugu digits (19 : 6), which would be an engine change
for all languages and is left to the rulebook's owner.

### 8. Gates and evaluation

| Gate / measure | What it guards | Where |
|---|---|---|
| **parity** | every other language renders byte-identically (34,314 renders, 5,023 readings, 3,472 parses) after any generated change | `frontend/experiments/rulebook_parity/dump.py`, `diff.py` |
| tests | rulebook and pack tests (340) | `frontend/regex_based/tests`, `frontend/questionnaire/tests` |
| robustness sweep | every Telugu form the study has (7,182) rendered: crashes, digits left, English words in the reading | ad hoc; 0 crashes, 0 digits left (round 10) |
| designed held-out per round | forms with other values than the questions, never asked (rounds 10-12) | `telugu_classes score10 --set 10/11/12` |
| **dev split** | diagnosis: unasked forms of the asked half (real-text amounts / times; class forms) | `telugu_eval --set dev`, `telugu.dev_forms` |
| **held-out split** | the report: the other half, never asked, scored once per round | `telugu_eval --set heldout`, `telugu_classes score` |
| value kept | the reading, parsed back with the language's number words and tables, gives the written value (hour and minutes, amount × scale, day / month / year, range ends, code digits) | `telugu_eval.read_value`, `telugu_classes.value_ok` |
| clean | the reading does not repeat a unit word the written form has (a parse that stopped early) | `telugu_eval` |
| Telugu-read, script share | a Telugu rule (not the English fallback) read it; ≥ 80% Telugu letters | both scorers |
| **silver** (evaluation only) | held-out forms read once by each model; the reading two agree on is the reference; even items for diagnosis, odd for the report; never read by a compiler | `telugu_classes build8 / silver` |
| native review sheet | the only accuracy measure for naturalness | `outputs/questionnaire/telugu_review.csv` |

Rules kept along the way: a criterion is written before each round's answers are read; checker fixes are applied to
every variant before comparing; a split leak found is fixed before scoring (round 7 found one, and two designed probes
that had come from a failure list were replaced).

### The loop

After a round, the current rules are rendered over the **asked half's unasked forms** (unlabelled text, never the
held-out half); a form is **residual** when a reader hands it to English, the value is lost, or a unit word is said
twice. Residual forms become the next round's questions (round 4: 119 of 120 English hand-offs; round 7: unit ranges,
percent, day ranges). For Hindi and Tamil the gap finder plays this role from render traces (words no fact consumed).

---

## 3. One form end to end

`400 కోట్ల రూపాయలను` ("400 crore rupees", accusative), a held-out news form.

1. **Questions.** Rounds 3-4 asked real forms like `1264 కోట్ల రూపాయల`, `6 కోట్ల రూపాయలు` (kind-neutral, written-only).
2. **Answers.** Sarvam: `… కోట్ల రూపాయలు`; Gemma keeps the written `రూపాయల`; Qwen sometimes misspells.
3. **Checks.** Many fail `aligned` (the core had no plural crore form) but are meaning-agreed: two models say
   `{v: 400, scale: crore, cur: INR}`.
4. **Evidence.** Crore before a word = కోట్ల (74 forms); a count before a scale combines (56 : 3); the written rupee word is
   kept (46 : 17); rupee stem = రూపాయ.
5. **Compile and emit.** Core: `FORMS[(crore, many, comb)] = కోట్ల`, `MULT_COMB = True`; `scale_words.tsv`: `కోట్ల → crore`;
   `MONEY.star`: `cue("currency_stem", ["రూపాయ"])`; `language.star`: `keeps_written_currency = True`; `CARDINAL.star`: the
   number reader; `context.py`: the combining hook.
6. **Render.** The next token `రూపాయలను` starts with the stem, so `400 కోట్ల` becomes a bare number (`num.scale_word`,
   n = 4,000,000,000) → `cardinal` = `నాలుగు వందల కోట్లు` → the hook sees a Telugu word next and combines → `నాలుగు వందల
   కోట్ల రూపాయలను`. Value kept, rupee word said once, as written. (Before round 5: `నాలుగు వందలు కోట్ల రూపాయలు రూపాయలను`,
   rupees said twice.)

`15 Nov`: the lexical answers agree on `నవంబర్` (≥ 2 models) → `month_names.tsv` `te` column; date shapes vote `(D, M)`
14 forms against 3 for `(M, D)` →
`reader("date", … say = "{cardinal(d)} {month_name(mo)}")` → `పదిహేను నవంబర్` (round 5: "fifteenth November").

---

## 4. Data contracts

```
question   {"set": "te6", "fmt": "C", "family": "date", "item": "te6.C.date.004", "surface": "15 Nov",
            "prompt": "...", "key": "te6|C|te6.C.date.004", "n": 1, "temperature": 0.0}      (+ "|s": n = 3, T = 0.8)
answer     {"key": "te6|C|te6.C.date.004", "texts": ["{\"spoken\": \"పదిహేను నవంబర్\", \"alternatives\": [...]}"]}
instance   {"kind": "money", "value": "400", "scale": "crore", "currency": "INR", "spoken": "..."}  (time / amount schema)
lexical    {"answer": "నవంబర్", "alternatives": ["నవెంబర్"]}
decision   a Counter of shapes / choices per form; decided() → winner or None
emitted    case(when = "...", say = "{cardinal(d)} {month_name(mo)}"),   # 14 forms
```

## 5. Thresholds in one place

| Where | Threshold |
|---|---|
| self-consistency | the reading equals ≥ 2 of 3 samples |
| script | ≥ 80% of letters in the language's script |
| sheet / lexical word | ≥ 2 models give it as the answer; a cue alternative: offered by ≥ 2 models |
| written-word role | ≥ 2 forms; scale role only right after the digits; currency role needs the agreed stem and a currency in the meaning |
| evidence decision | ≥ 2 forms and ≥ 2 × the runner-up |
| case learner | ≥ 70% precision, ≥ 2 support, one vote per form (≥ 2 models), value-only conditions |
| written compiler table value | ≥ 3 answers, ≥ 75%, lift ≥ 1.25; consistency pass at 50% |
| number core from real text | fills a missing form only; majority with ≥ 2 forms |

## 6. Running a round

```
python -m eval.experiments.questionnaire.telugu_classes build7          # or telugu round4 / build / build8: questions
git commit …                                                            # jobs run a committed snapshot
python -m frontend.experiments.retrieval_research.campaign --state outputs/questionnaire/campaign.json \
    submit te7_<model> --queue debug --walltime 00:25:00 --phase te7 -- {python} -m eval.experiments.questionnaire.job \
    answer --model <model> --only te7 --out {out}                       # then poll, pull; merge answers by key
python -m eval.experiments.questionnaire.telugu_classes evidence --models sarvam,gemma4_e4b,qwen27b   # read the votes
python -m eval.experiments.questionnaire.telugu_round2_apply --models … --write    # written-side words
python -m eval.experiments.questionnaire.telugu_build --models … --write           # number core
python -m eval.experiments.questionnaire.telugu_rules --models …                   # emit rules, tables, hooks
python -m eval.experiments.questionnaire.telugu_eval --models … --set dev          # diagnose
python -m frontend.experiments.rulebook_parity.dump OUT.json && … diff BASE.json OUT.json    # parity gate
python -m eval.experiments.questionnaire.telugu_eval --models … --set heldout      # report, once
python -m eval.experiments.questionnaire.telugu_classes score | silver --half test # classes; silver reference
```

(Locally: `PYTHONPATH=. uv run --no-project --python 3.12 --with starlark-pyo3 --with numpy python -m …`.)

## 7. Where it stands and what is open

Telugu held-out, value kept (reference-free): amounts 97.6%, times 92.6%, dates 97%, years 100%, ranges 77%, phones 100%
(Telugu digits), codes 99% (from 17.6, 58.9, 0, 0, 48, English, English before rounds 5-10); designed held-out of round 10:
ordinals 8 / 8, two-digit-year dates, scores, temperatures, phones, codes all 3 / 3; against the silver reference (test half, forms two models agree on): amounts 7 / 7,
times 10 / 10, years 2 / 2, dates 3 / 5, ranges 6 / 11; Hindi / Tamil / English unchanged (parity 0 differences). Open: codes in Telugu digits
(engine policy), paise (no majority yet), a unit word inside a range stays as written (engine, Tamil too), naturalness
(years before 2000 say ఒక వేయి …; the silver round and a native reviewer are the measures), and the value checks prove the
value is said, not that a speaker would say it that way.
