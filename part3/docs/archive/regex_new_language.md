# How to add a language to the regex renderer

This guide adds a new language `xx` to the regex renderer (`frontend/regex_based/`), so that `xx-en` agent replies are read
aloud in `xx` and English. You work through it in two halves:

1. **Decide.** Answer the questions in the decision sheet (step 1) with a native speaker. Every question is a choice the
   renderer has to make for every reply, and the code cannot make it for you.
2. **Write.** Put each answer in the rule file that holds it (steps 2 to 8). You write rule files, not engine code: every
   language and every written shape of the renderer lives in the rulebook, `frontend/regex_based/rules/`. The engine around
   it stays the same. The format is described in `frontend/regex_based/rules/README.md`. Read that page first.

The structure behind this guide is in `frontend/regex_based/GUIDE.md` (sections 1 and 4). This guide uses Hindi (`hi`) and
Tamil (`ta`) as worked examples, because their answers are already in the rules: `rules/hi/` and `rules/ta/`.

This guide covers the renderer only. A working `xx-en` pair also needs a tagger that emits `.xx` labels and a transliterator
for romanised `xx` words and names. Step 8 lists those and the other places outside the renderer.

## What you create

```
frontend/regex_based/
  verbalisers/xx.py               number words, in Python (step 2)
  rules/
    index.star                    add "xx" to languages(...) (step 7)
    xx/
      language.star               identity, pair policies, spoken words, numerals, hooks, exceptions (step 3)
      MONEY.star DATETIME.star    one file per v5 class: written cues and readers (step 4), and any written
      CARDINAL.star ...           shapes of your own (step 5)
      functions.py, context.py    only if a rule is clearer in Python (step 6)
frontend/data/*.tsv               a column named xx in each table of spoken words (step 6)
```

Copy `rules/hi/` as the starting point if `xx` is written in its own script and has idiomatic fractions or gender. Copy
`rules/ta/` if `xx` is agglutinative, with case endings glued onto words and numbers.

## Before you start

You need:

- the ISO 639-1 code of the language. It becomes the label suffix (`B-MONEY.xx`), the span tag (`<xx>`), the table column
  name and the package name;
- the Unicode block of its script, and the code point of its digit zero if it has native digits;
- a native speaker who knows how call-centre and banking agents talk, because the renderer speaks the way an agent reads a
  reply out, not the way a grammar book writes it;
- 50 to 100 real agent replies in `xx-en`, with amounts, dates, times, phone numbers, codes, units and short forms. You
  test every answer in the decision sheet against them.

## Step 1. Fill in the decision sheet

Write the answers down before you write code. Each row names the question, shows the Hindi and Tamil answers the code
uses today, and says where your answer goes:

| The sheet says | You write |
|---|---|
| `Language.<field>` | a `language(<field> = ...)` argument in `rules/xx/language.star` |
| words `<name>` | an entry of `words = {...}` in `rules/xx/language.star` |
| read `<reader>` | `reader("<reader>", cases = [...])` in `rules/xx/<CLASS>.star`, the class of the row's section |
| cue `<key>` | `cue("<key>", [...])` in `rules/xx/<CLASS>.star` |
| context `<hook>` | a Python function in `rules/xx/context.py`, declared with `hook(...)` (step 6) |
| table `<file>` | a column of `frontend/data/<file>` (step 6) |

### 1.1 Script and identity

| # | Question | Hindi | Tamil | Your answer goes in |
|---|---|---|---|---|
| S1 | Language code | `hi` | `ta` | `Language.code` |
| S2 | Unicode block of the script | U+0900-U+097F | U+0B80-U+0BFF | `Language.script` |
| S3 | Native digit zero, if the script has digits | U+0966 (०) | U+0BE6 (௦) | `Language.digit_zero` |
| S4 | Sentence-final mark the TTS expects after a word of the language | `।` | `.` | `Language.full_stop` |

### 1.2 Numbers

These answers go into `verbalisers/xx.py` (step 2). Get them right first: every other class reads its numbers here.

| # | Question | Hindi | Tamil |
|---|---|---|---|
| N1 | Is 1-99 regular (tens + units) or a list of 100 words to learn? | 100 irregular words (`NUM` list) | regular tens + units, with sandhi at the join (இருபத் + தைந்து) |
| N2 | Grouping above 1,000: Indian (lakh, crore) or international (million)? | Indian: हज़ार, लाख, करोड़ | Indian: ஆயிரம், லட்சம், கோடி |
| N3 | Does a number change form when another part follows (combining forms)? | no | yes: ஆயிரம் / ஆயிரத்து, நூறு / நூற்று, கோடி / கோடியே |
| N4 | Irregular special forms (3000, 1 lakh) | none | மூவாயிரம், ஒரு லட்சம் |
| N5 | How is a decimal read? The word for the point, and the digits after it | दशमलव, digits one by one | புள்ளி, digits one by one |
| N6 | Idiomatic fractions of a number: 1.5, 2.5, x.5, x.25, x.75 | डेढ़, ढाई, साढ़े x, सवा x, पौने x+1 | x.5 as one word for 1-12 (இரண்டரை); other decimals with புள்ளி |
| N7 | How is a year read? | 1100-1999 in hundreds (उन्नीस सौ सैंतालीस); other years as the cardinal | the cardinal |
| N8 | Ordinal formation: suffix, and irregular first few | पहला, दूसरा, तीसरा, चौथा, छठा; else +वां | முதலாவது; else +ஆவது |
| N9 | Do ordinals agree with their noun (gender, case)? | yes: चौथी EMI, दसवें floor से | no |
| N10 | How is a digit string read (phone numbers, codes)? | digit words one by one | digit words one by one |
| N11 | Parts of the day said with a clock time | सुबह / दोपहर / शाम / रात, by hour | காலை / மதியம் / மாலை / இரவு, by hour |

### 1.3 Money

| # | Question | Hindi | Tamil | Goes in |
|---|---|---|---|---|
| M1 | Word order: number then currency, or currency then number? | number, currency (पाँच सौ रुपये) | number, currency | read `amount` |
| M2 | The home currency and its minor unit | रुपये, पैसे | ரூபாய், பைசா | words `currency_major`, `currency_minor` |
| M3 | How is a scaled amount read? (2.5 lakh) | ढाई लाख रुपये | இரண்டரை லட்சம் ரூபாய் | read `amount`, table `scale_readings.tsv` |
| M4 | Is a scaled decimal turned into a whole number? (₹3.25 cr) | no | yes: மூன்று கோடியே இருபத்தைந்து லட்சம் ரூபாய் | read `amount` |
| M5 | Foreign currencies: a word for each, or read in English? | Hindi words (डॉलर, सेंट) | Tamil word if the table has one, else English | table `currencies.tsv` columns `xx_major`, `xx_minor` |
| M6 | A currency word written in the reply's script: say it back as written? | no | yes (யூரோக்கள்) | `Language.keeps_written_currency` |
| M7 | Price per unit (₹500/kg): order and form | पाँच सौ रुपये प्रति किलो | ஒரு கிலோ ஐந்நூறு ரூபாய் ("one kilo, 500 rupees") | read `amount_per` |
| M8 | Salary per year (₹12 LPA) | प्रति वर्ष | ஒரு வருடத்துக்கு | words `per_annum_amount` |
| M9 | A range (₹2-3 lakh): say the currency once at the end, or on both ends? | once | once, but twice when the reply wrote it twice | words `currency_tails`, `currency_on_each_end` |

### 1.4 Time

| # | Question | Hindi | Tamil | Goes in |
|---|---|---|---|---|
| T1 | The clock word after the hour | बजे | மணி | read `clock` |
| T2 | How are minutes said? | चार बजकर दस मिनट | நான்கு மணி பத்து நிமிடம் | read `clock` |
| T3 | Idioms for :15, :30, :45 | सवा चार, साढ़े चार, पौने पाँच बजे; डेढ़ / ढाई for 1:30 / 2:30 | நான்கரை மணி for :30 only | read `clock` |
| T4 | Where does the part of the day go? | before: शाम चार बजे | before: மாலை நான்கு மணி | read `time` |
| T5 | How is a 24-hour time read (16:30)? | as the 12-hour time with the part of the day | as the 12-hour time with the part of the day | read `time`, read `override` |
| T6 | Time range (4-7 PM): the joiner, and a closing word | से ... तक | முதல் ... வரை | words `range_to`, `range_close` |

### 1.5 Dates

| # | Question | Hindi | Tamil | Goes in |
|---|---|---|---|---|
| D1 | Order of day, month and year | day month year | month day year | read `date` |
| D2 | Is the day said as a cardinal or an ordinal? | cardinal (पंद्रह अगस्त) | cardinal (நவம்பர் பதினைந்து); ordinal + தேதி for numeric dates | read `date` |
| D3 | Month names | table | table | table `month_names.tsv` column `xx`, `month_surfaces.tsv` rows |
| D4 | Weekday names | table | table | table `weekdays.tsv` column `xx` |
| D5 | A day with no month (5 तारीख): the date noun | तारीख | தேதி | read `date_special` |
| D6 | A date written in digits (27.10.2023): read like any date, or in a special order? | like any date | month, ordinal day, தேதி, year | context `fact_in_context` |
| D7 | Decades (1990s) | उन्नीस सौ नब्बे के दशक | year + கள் | read `date_special` |
| D8 | Financial year (2024-25) | year + the last two digits | year + the last two digits | read `date_special` |
| D9 | "2nd and 4th Saturday": the form of the ordinal before a noun | oblique: दूसरे और चौथे शनिवार | the ordinal | read `ordinal_before_noun`, words `and_` |

### 1.6 Quantities, units and percentages

| # | Question | Hindi | Tamil | Goes in |
|---|---|---|---|---|
| Q1 | Unit words (kg, GB, km, hours) | किलो, जीबी ... | கிலோ, ஜிபி ... | table `units.tsv` and `unit_words.tsv`, columns `xx` and `xx_plural` |
| Q2 | Do units take a plural after numbers above one? | no | some do (நிமிடங்கள்) | the `xx_plural` column |
| Q3 | "One" before a unit: the cardinal, or a special word? | the cardinal | ஒரு | words `one_before_unit` |
| Q4 | Quantity per unit (1.5 GB/day) | प्रति दिन | ஒரு நாளுக்கு (dative) | read `per_unit`, table `number_per_units.tsv` |
| Q5 | The percent word | प्रतिशत | சதவீதம் | words `percent`, read `percent` |
| Q6 | Percent per annum (8% p.a.) | सालाना | ஆண்டுக்கு | words `per_annum_pct` |
| Q7 | Fractions on their own: ½, ¼, ¾, ⅓, 2/5 | आधा, पाव, पौन, एक तिहाई, दो बटा पाँच | அரை, கால், முக்கால், மூன்றில் ஒரு பங்கு | read `fraction` |
| Q8 | "24x7", "140/90", "3:1" | चौबीस बाई सात, तीन अनुपात एक | இருபத்துநான்கு பை ஏழு, மூன்றுக்கு ஒன்று | read `by` |

### 1.7 Ranges, scores and signs

| # | Question | Hindi | Tamil | Goes in |
|---|---|---|---|---|
| R1 | The word between two ends of a range | से | முதல் | words `range_to` |
| R2 | Minus and plus | माइनस, प्लस | மைனஸ், பிளஸ் | words `minus`, `plus` |
| R3 | A score or ratio (3:1, 178/6, 4.9/10, 2x3, 3 × 10): how each relation is said | अनुपात, पर, बटा, बाई, गुना | dative of the first number, பை, பெருக்கல் | read `score_join` |
| R4 | Symbols standing alone between words (/, +, ~, =, #) | या, और, लगभग, बराबर है, हैश | அல்லது, மற்றும், தோராயமாக, சமமாக, ஹேஷ் | words `standalone_symbols` |
| R5 | Symbols inside text the sweep reads (& @ + % # =) | table | table | table `symbol_words.tsv` column `xx` |

### 1.8 Codes, names and titles

| # | Question | Hindi | Tamil | Goes in |
|---|---|---|---|---|
| C1 | Are phone numbers and codes read with the language's digit words or English ones? | English (`identifier` refuses Hindi) | Tamil digit words when read in Tamil | read `identifier`, `Language.reads_codes` |
| C2 | E-mail and UPI handles | English | English | read `upi` |
| C3 | Names: does the names table have a column for the script? | yes (Devanagari) | yes (Tamil) | `frontend/data/names.tsv` (step 8) |
| C4 | Titles (Shri, Smt, Thiru) and their spoken form | table | table | `name_titles.tsv` rows with `lang` = `xx` |
| C5 | Short forms the language writes (A/c, Govt.) | table | table | `short_forms.tsv` rows (step 8) |

### 1.9 Pair policies

These are decisions about a whole `xx-en` reply, not about one class. They go on the `Language` object.

| # | Question | Hindi | Tamil | Field |
|---|---|---|---|---|
| P1 | In which language is a number the tagger missed read? | Hindi | English | `untagged_fact_lang` |
| P2 | Are romanised words of the language written in its script before routing, or one by one while rendering? | while rendering | before routing | `translit_before_routing` |
| P3 | Is a fact labelled with another Indic language read in English instead? | no | yes | `other_native_as_english` |
| P4 | Does the language glue case endings onto the word before? (A unit followed by a glued ending is then left as written.) | no | yes | `glues_case_endings` |

### 1.10 How people write it

The parsers and the router must recognise the words people write in `xx-en` replies, in the native script and in
romanised form. Collect every spelling from your sample replies and declare them with `cue(key, [...])` in the class file of the key
(`rules/hi/` shows which file holds which key). Each key is documented in `languages/cues.py` (`CUES`): where the code uses
it and what goes in it. Leave a key out if the language has no such word.

| Key | Hindi example entries | Tamil example entries |
|---|---|---|
| `ordinal_suffix` | वां, वीं, वें | ஆவது, வது, ஆம் |
| `range_joiner` | se, से | தொடங்கி, முதல் |
| `range_joiner_glued` | | `-?இ?லிருந்து` |
| `range_close` | tak, तक | வரை, varai |
| `currency_head`, `currency_tail` | `रु\.?`; रुपये, rupaye | `ரூ\.?`; ரூபாய் |
| `currency_cue`, `currency_written`, `currency_word`, `currency_stem`, `money_cue` | रुपय, rupe, लाख, करोड़ | ரூ, லட்சம், கோடி |
| `paise_word` | पैसे, पैसा | பைசா |
| `percent_cue`, `percent_range_joiner` | प्रतिशत; se, से | சதவீத |
| `per_word`, `per_annum` | प्रति; सालाना, प्रति वर्ष | |
| `clock_word`, `clock_mark`, `night_word` | baje, बजे; रात, raat | மணி, மணிக்கு; இரவு |
| `date_noun`, `year_before`, `year_after`, `fy_word` | तारीख; सन, साल; ई.; वित्त वर्ष | தேதி; ஆண்டு; ஆம் ஆண்டு |
| `fraction_word_alone` | dedh, ढाई | |
| `follows_number`, `untagged_fact_cue`, `untagged_time_cue` | लाख, बजे, hazaar | லட்சம், மணி |
| `gold_word`, `version_word` | सोना; वर्जन | தங்கம்; வெர்ஷன் |

Entries are regex fragments. Escape a literal dot (`rs\.`). The registry joins the languages in the order en, hi, ta, then
yours, and puts the shared symbols and digit shapes around them.

Also add your spellings to these tables, which the parsers rewrite before parsing:

- `native_cue_words.tsv`: words for rupees, percent and the clock word (`kind` = currency, percent or time);
- `scale_words.tsv`: lakh, crore and thousand in your script and in romanised form;
- `month_surfaces.tsv`: every written month word;
- `period_words.tsv`: words for morning, evening and night, with am or pm.

## Step 2. Write the number words

Number words stay in Python, because they are arithmetic: `frontend/regex_based/verbalisers/<xx>.py`. The rule files name
the module with `numerals("frontend.regex_based.verbalisers.xx")`, and every public function in it becomes callable in your
rule expressions. These functions are required, because the shared code calls them:

| Function | Returns | Example (Hindi) |
|---|---|---|
| `cardinal(n: int) -> str` | the cardinal, Indian grouping if N2 says so | `cardinal(250000)` -> `दो लाख पचास हज़ार` |
| `ordinal(n) -> str` | the ordinal (N8) | `ordinal(3)` -> `तीसरा` |
| `quantity(v) -> list[str]` | readings of a decimal, the one to say first (N5, N6) | `quantity(2.5)` -> `["ढाई", "दो दशमलव पाँच"]` |
| `point_digits(v) -> str` | the digits after the decimal point | `point_digits(2.75)` -> `सात पाँच` |
| `digits(s: str) -> str` | a digit string, one word per digit (N10) | `digits("042")` -> `शून्य चार दो` |

Add `year(y)` if N7 is not "the cardinal", and `daypart(...)` if N11 has parts of the day. Use
`english.split_decimal` and `english.format_decimal` to split a decimal: they never round a value into another one.

Test the module on its own before you go on. Read every number from 0 to 120, then the round numbers to a billion, then 30
random six-digit numbers, aloud with the native speaker.

## Step 3. Write `language.star`

`rules/xx/language.star` declares the language:

```python
language(
    name = "Xx",
    script = [0x0980, 0x09FF],              # S2: the Unicode block
    digit_zero = 0x09E6,                    # S3
    full_stop = ".",                        # S4
    untagged_fact_lang = "xx",              # P1
    translit_before_routing = False,        # P2
    other_native_as_english = True,         # P3
    glues_case_endings = False,             # P4
    reads_codes = False,                    # C1
    keeps_written_currency = False,         # M6
    words = {"decimal_point": "...", "range_to": "...", ...},
)
numerals("frontend.regex_based.verbalisers.xx")
reader("override", otherwise = "none", cases = [])   # your exceptions; see below
```

The `words` fields are your answers to N5 (`decimal_point`), R1 (`range_to`), T6 (`range_close`), R2 (`minus`, `plus`),
D9 (`and_`), Q5 (`percent`), Q6 (`per_annum_pct`), M8 (`per_annum_amount`), M2 (`currency_major`, `currency_minor`), M9
(`currency_tails`, `currency_on_each_end`), Q3 (`one_before_unit`) and R4 (`standalone_symbols`). `standalone_symbols` must
have exactly the keys of the English one. The registry checks this at import.

The `override` reader holds anything the shared composition gets wrong for `xx`. Leave its cases empty until a test shows
you need one. Hindi needs it for years in hundreds and for 24-hour times, English for "one rupee". Tamil needs none.

## Step 4. Write the readers and cues, one file per class

For each v5 class, create `rules/xx/<CLASS>.star` with that class's `cue(...)` lines (step 1.10) and readers. Every
reader in `languages/base.py` (`READERS`) must exist; the registry refuses a language that lacks one.

| File | Readers | Decisions they hold |
|---|---|---|
| `CARDINAL.star` | `number` | N5, N6 |
| `ORDINAL.star` | `ordinal`, `ordinal_before_noun` | N8, D9 |
| `FRACTION.star` | `fraction` (args `w`, `a`, `b`) | Q7 |
| `SCORE.star` | `by`, `score_join` (args `relation`, `out`, `word`) | Q8, R3 |
| `MEASURE.star` | `percent`, `per_unit` (arg `unit`) | Q4, Q5 |
| `MONEY.star` | `amount`, `amount_per` (args `spec`, `core`) | M1-M5, M7 |
| `DATETIME.star` | `clock` (args `h`, `m`), `time`, `date`, `date_month_year`, `date_day_range`, `date_special` | T1-T5, D1-D8, N7 |
| `ID.star` | `identifier` | C1. Use `fail("...")` if codes are never read in `xx`. |
| `EMAIL.star` | `upi` | C2 |
| `NAME.star` | `name` | C3 |

A reader is a list of cases; the first case whose `when` holds gives the reading. Hindi's clock times:

```python
reader("clock", args = ["h", "m"], cases = [
    case(when = "m == 0",  say = "{cardinal(h)} बजे"),
    case(when = "m == 15", say = "सवा {cardinal(h)} बजे"),
    case(when = "m == 45", say = "पौने {cardinal(h % 12 + 1)} बजे"),
    case(say = "{cardinal(h)} बजकर {cardinal(m)} मिनट"),
])
```

The shared composition in `readings.canonical` handles ranges, negatives, units, plus signs and per-annum forms with your
`words`. Your readers hold only what differs between languages. The expression language and its functions are listed in
`rules/README.md`.

## Step 5. Add the written shapes only your language has

The common rules (`rules/common/`) parse the shapes every language shares: digits, dates in digits, `₹`, `%`. If `xx`
writes a fact with its own words in a way those rules do not read, add a `parse_rule(...)` in `rules/xx/<CLASS>.star`. Tamil
does this for ordinal dates (`8ஆம் தேதி March`), with `order` values that place them between two common rules:

```python
parse_rule(kind = "DATE", stage = "pre", id = "ta.date.day_month", order = 31,
           match = r"(\d{1,2})" + ORD_SFX + r"\s*(?:தேதி)?\s*(" + MONTH_WORD + r")(?:\s*,?\s*(\d{4}))?",
           when = "1 <= int(g1) <= 31 and month_number(g2)",
           value = '{"type": "date", "d": int(g1), "mo": month_number(g2), "y": int(g3) if g3 else None, "ord": True}',
           examples = ["8-ம் March"])
```

Give every rule `examples`. The tests parse each example and fail if a different rule takes it.

## Step 6. Add Python where a rule is clearer in Python, and the table columns

Three places hold Python, from smallest to largest (`rules/README.md`, "The Python fallback"):

| Where | When | Example |
|---|---|---|
| `rules/xx/functions.py`, declared with `functions(...)` | a calculation inside a reading | Tamil `whole_scaled` (₹3.25 cr as a whole number) |
| a resolver, `reader(name, resolver="module:function")` | a whole reader is clearer in Python | none in Hindi or Tamil today |
| `rules/xx/context.py`, declared with `hook(name, "module:function")` | the reading changes with the words around the fact (N9, D6) | Hindi ordinal agreement; Tamil numeric dates and sandhi |

The hook names and their arguments are in `languages/base.py` (`CONTEXT_HOOKS`). `split_amounts` and `after_routing` run
for replies of your pair only. `after_time` and `tidy` run for every reply, so gate them on your own script. Import `parse`
and `tokens` inside the function, as the Tamil hooks do.

Add a column named `xx` to each table of spoken words, and fill every row:

| Table | Column(s) | Answer |
|---|---|---|
| `units.tsv`, `unit_words.tsv` | `xx`, and `xx_plural` if Q2 says so | Q1, Q2 |
| `number_per_units.tsv`, `amount_per_units.tsv` | `xx` | Q4, M7 |
| `scale_readings.tsv` | `xx` | M3 |
| `currencies.tsv` | `xx_major`, `xx_minor` | M5 |
| `month_names.tsv`, `weekdays.tsv` | `xx` | D3, D4 |
| `symbol_words.tsv` | `xx` | R5 |

An empty cell is read as an empty word, so fill every row. The loaders in `tables.py` find the column by its name.

## Step 7. Register the language

1. Add `"xx"` at the end of `languages(...)` in `rules/index.star`.
2. Run `python -m frontend.regex_based.rulebook.report`. The rulebook loads, the registry checks every language, and the
   report lists your readers and rules by class. A missing reader, an unknown cue key or a bad expression fails here with
   the file and rule id.

## Step 8. Change the places outside the renderer

The renderer reads from these, and none of them is part of the rulebook yet:

- `shared/semiotic.py`: the `lang` set of the tagger (`en`, `hi`, `ta`). The tagger must be retrained to emit `.xx`.
- `frontend/common/names.py` and `frontend/data/names.tsv`: the names table has positional columns for Devanagari and
  Tamil. Add a column for the new script and a branch in `names.forms`.
- `frontend/common/short_forms.py`: `short_forms.tsv` rows are checked against `("en", "hi", "ta")`. Add `xx` to that check.
- `frontend/data/glued_suffixes.tsv` and `tokens.py`: romanised Tamil endings after a hyphen (`ta_roman`) and Hindi
  postpositions after a number (`hi_roman`) are two separate rules in the tokenizer. If `xx` glues endings in romanised
  text, add a kind and a rule.
- `frontend/data/fraction_words.tsv` and `parse.fraction_words_to_*`: the idiomatic fraction words (saade, sawa, paune) are
  Hindi, and the clock-word lookahead there lists Hindi words only.
- `tags/*.accepted*` and `readings.accepted`: the readings the eval scorer accepts list Hindi, English and Tamil forms by
  name. Add `xx` forms there before you score `xx` replies.
- `frontend/common/indicxlit.py`: transliteration of romanised words and names.

## Step 9. Test it

1. Write golden cases for every row of the decision sheet in a new `frontend/regex_based/tests/test_<xx>_readers.py`, one
   `assert readings.canonical(spec, "xx") == "<words>"` per answer. `tests/test_tamil_readers.py` is the model.
2. Render your sample replies with gold labels and read the output aloud with the native speaker:
   `render.render(raw, labels, "xx-en", trace=t)`. Every digit and symbol must be gone (the sweep guarantees it), and every
   fact must say the value written. `t["rendered"][i]["rules"]` names the rules behind each fact, so a wrong reading leads
   to the rule to fix.
3. Run `pytest frontend/regex_based/tests` and `frontend/regex_based/tests/run_all.sh`. Nothing in Hindi, English or Tamil
   may change: your cue words join shared patterns. `frontend/experiments/rulebook_parity/` compares every render of two
   checkouts byte for byte.

## Known gaps in the structure

These are places where the structure is still looser than this guide. Each one is safe to leave, but know about it:

- **Overlapping cue lists.** Six cue keys list currency words and two list clock words, because the rules that use them were
  tuned separately. A new language fills all of them. Merging them changes what parses, so it needs its own measured change.
- **The router's fraction words** (`fraction_word_alone`) differ from `fraction_words.tsv` by two spellings (ढ़ाई, देढ़).
- **Accepted readings** are not per language (step 8).
- **Some parsers are still Python resolvers**: foreign currencies, compound and range amounts (`tags/money.py`), clock
  times with native words and time ranges (`tags/clock.py`), weekdays and two-date spans (`tags/dates.py`), URLs and
  loose e-mail handles (`tags/email.py`). They are declared in `rules/common/` with their ids, so they appear in traces,
  but changing them means changing Python.
- **The `english_script` speaking style** in `render.py` applies to `ta-en` only, because that is the pair the study
  covered.
