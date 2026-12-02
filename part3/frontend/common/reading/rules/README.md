# The rulebook: rule files of the reading library

The reading library (`frontend/common/reading/`) keeps the rulebook of the regex renderer, which is removed (`docs/archive/README.md`). The
span renderer (`frontend/renderer/`) and the p3 scorer still call its parsers and readers; the span renderer's own rule book is `frontend/renderer/rules/`. Everything the
library knows about a language or a written shape is declared here. The Python engine around it (`rulebook/`: loader, expression language, helpers;
`parse.py`, `readings.py`, `tokens.py`, `tags/`) holds no language and no written shape of its own. To fix a wrong reading in the library, add a written form, or add a language to it, you edit files in this folder.

The files are [Starlark](https://github.com/bazelbuild/starlark/blob/master/spec.md), the configuration language of Bazel.
Starlark reads like Python and has variables, loops, functions, list comprehensions and `load()`. It has no I/O, no clock
and no randomness, so the same files always give the same rules. Use loops and functions to generate rows instead of
copying them.

This page is the reference for the format. The steps of adding a language to the removed regex renderer: `docs/archive/regex_new_language.md`.

## Layout

```
rules/
  index.star              languages("en", "hi", "ta", "te"): the languages, in registry order
  lib/shapes.star         shared helpers that other files load(); they declare nothing
  common/<CLASS>.star     the written shapes every language shares, one file per v5 class
  <code>/language.star    one language: identity, pair policies, spoken words, numerals, hooks, exceptions
  <code>/<CLASS>.star     that language's written cues and readers for one v5 class
  <code>/*.py             Python fallbacks for that language: `context.py` (hooks; hi, ta, te), `functions.py` (helpers; ta, te)
```

A file in `common/` or a language folder is named after a v5 class (`docs/components/tags_v5.md`): `MONEY`, `MEASURE`, `DATETIME`,
`CARDINAL`, `ORDINAL`, `FRACTION`, `RANGE`, `SCORE`, `PHONE`, `EMAIL`, `ID`, `LETTERS`, `TITLE`, `SHORT`, `NAME` or `PLAIN`.
The loader refuses any other name (`loader.CLASSES`); a language folder holds the classes it reads (`te` has no EMAIL, RANGE, SCORE, NAME). A rule's class is the file it is declared in, and its id says so (`hi.MONEY.amount`).

## How a fact flows through the rules

```
written span "₹2.5 cr", reader kind AMT
   │
   │  parse rules of kind AMT, stage by stage: pre -> strict -> more (common/MONEY.star, <code>/MONEY.star)
   ▼
spec {"type": "amount", "v": 2.5, "scale": "crore"}        no language in it
   │
   │  readings.canonical(spec, "hi"): the shared composition (ranges, units, negatives, plus, per annum ...)
   │  calls the readers of the reading language (hi/MONEY.star: reader "amount") and its spoken words
   ▼
"ढाई करोड़ रुपये"
```

Every rule that produces a result records its id. `render(..., trace=t)` puts the ids behind each fact in
`t["rendered"][i]["rules"]`: for example `["amount.rupees", "hi.MONEY.amount#3"]`. A wrong span leads back to the rule
that made it.

## Declaring functions

These functions exist in every rule file. The loader checks every argument and fails with the file name.

### In `index.star`

| Function | What it declares |
|---|---|
| `languages(*codes)` | The languages and their order. Every code needs a folder with `language.star`. |

### In a language folder

| Function | What it declares |
|---|---|
| `language(name=, script=, digit_zero=, full_stop=, words=, <policies>)` | The language. `script` is the Unicode block `[lo, hi]` of its script (`None` for Latin). `words` holds the spoken function words (the fields of `Words` in `languages/base.py`). The policies are `untagged_fact_lang`, `translit_before_routing`, `other_native_as_english`, `reads_codes`, `glues_case_endings` and `keeps_written_currency`. |
| `numerals(module)` | The Python module with the language's number words: `cardinal`, `ordinal`, `quantity`, `digits`, `point_digits`, and anything else it defines. Its public functions become callable in expressions. |
| `functions(module)` | A Python module of extra helper functions that expressions can call (the Python fallback for an expression that is easier to write in Python). |
| `cue(key, words)` | Written spellings for one cue key. The keys and their meanings are in `languages/cues.py` (`CUES`). |
| `reader(name, cases=, args=, otherwise=)` | A reader: how one kind of value is said. See [Readers](#readers). |
| `reader(name, resolver="module:function")` | A reader written in Python. |
| `hook(name, "module:function")` | A Python function the engine calls at a fixed point, for a change that needs the words around a fact. The hook names are in `languages/base.py` (`CONTEXT_HOOKS`). |
| `case(when=, let=, say=, value=, id=)` | One case of a reader. It returns a plain value for `reader(cases=[...])`. |

### Anywhere (usually `common/`)

| Function | What it declares |
|---|---|
| `parse_rule(kind, stage, id, match=, flags=, on=, when=, let=, check=, value=, order=, examples=)` | A written shape. See [Parse rules](#parse-rules). |
| `parse_rule(kind, stage, id, resolver="module:function", order=, examples=)` | A parser written in Python: `function(text) -> spec or None`. |

## Readers

A reader turns a value into words. It is a list of cases. The first case whose `when` is true gives the reading:

```python
reader("clock", args = ["h", "m"], cases = [
    case(when = "m == 0",  say = "{cardinal(h)} बजे"),
    case(when = "m == 30", value = '{1: "डेढ़ बजे", 2: "ढाई बजे"}.get(h, "साढ़े " + cardinal(h) + " बजे")'),
    case(say = "{cardinal(h)} बजकर {cardinal(m)} मिनट"),
])
```

- `args` names the inputs. The default is `["spec"]`: one value, whose fields (`v`, `scale`, `h`, `m` ...) are names in the
  expressions. `spec` is the whole value.
- `when` is an expression. A case without `when` always applies.
- `let` is a dict of names computed in order, each from an expression. Later names can use earlier ones.
- `say` is a template: text with `{expression}` parts, like a Python f-string.
- `value` is an expression for readings that are easier to compute than to template. It may return a list, as
  `score_join` does.
- `otherwise="fail"` (the default) raises an error when no case applies. `otherwise="none"` returns None, which is what
  `override` uses.

Every language defines the readers listed in `languages/base.py` (`READERS`). The registry refuses a language that lacks
one. A language can define more readers and call them with `use("name", ...)`.

The reader `override` holds a language's exceptions to the shared composition. It runs before the composition, and
returns None when the language has no exception for the value. Hindi uses it for years in hundreds and 24-hour times.
English uses it for "one rupee".

## Parse rules

A parse rule recognises one written shape of a reader kind (`AMT`, `TIME`, `DATE`, `NUM`, `PCT`, `ID`, `UPI`) and builds its
spec:

```python
parse_rule(kind = "DATE", stage = "strict", id = "date.d_m_y", order = 20,
           match = r"(\d{1,2})[/.-](\d{1,2})[/.-](\d{2,4})",
           check = "1 <= int(g1) <= 31 and 1 <= int(g2) <= 12",
           value = '{"type": "date", "d": int(g1), "mo": int(g2), "y": int(g3) + 2000 if int(g3) < 100 else int(g3)}',
           examples = ["15/08/2025", "15-08-25"])
```

How the engine runs one rule on a text:

1. It applies the `on=` transform: `text` (as given), `native` (native scale, currency, percent and clock words rewritten
   to English), `ascii` (native digits to ASCII), `squashed`, `fraction_slash` or `edge_punct`.
2. It runs `match` as a full match. If the regex does not match, the next rule runs.
3. The groups are the names `g1`, `g2` ... (and named groups by their name). `s1`, `e1` ... are where each group starts and
   ends. `text` is the transformed text and `raw` the text before the transform.
4. If `when` is false, the next rule runs.
5. The engine computes the `let` names.
6. If `check` is false, the stage stops with no result. This is how a rule says "this is my shape, and it is invalid".
7. `value` is the spec. A value of None lets the next rule run. A value of `STOP` stops the stage.

Stages: `parse_fact` runs `pre`, then `strict` (on the text as written, then cleaned), then `more`. Rules of a stage run in
ascending `order`. A language's own shapes go in its folder, and their `order` places them among the common rules: Tamil
ordinal dates use orders 30-32, between the weekday rule (20) and the apostrophe-year rule (40). Any other stage name is a
sub-chain that a rule calls with `stage(kind, name, text)`. NUM uses `plain` and `fraction`.

`examples` are written forms the rule must parse. No test in the tree parses them at HEAD (`test_rulebook.py` went with the regex renderer); the loader only stores them. Write them anyway: they document the rule.

### Macros in `match`

Patterns that depend on cue words or tables use macros. The engine expands them when the rulebook loads:

| Macro | Expands to |
|---|---|
| `<<cue:KEY>>` | Every language's entries for the cue key, joined with `\|` (wrap it in `(?:...)`) |
| `<<cue:KEY:latin>>` | Only the entries written in Latin script (romanised words); native-script entries reach a rule through `on="native"` instead |
| `<<range_sep>>` | A range joiner with optional spaces: the glued joiners, dashes and `range_joiner` cues |
| `<<num>>` | A number with optional commas and decimals |
| `<<units>>`, `<<per_units>>` | The written units of `units.tsv` / `number_per_units.tsv` |
| `<<scale:number>>`, `<<scale:amount>>` | Scale words from `scale_words.tsv` |

## The expression language

`when`, `let`, `check`, `value` and the `{...}` parts of `say` are expressions: a safe part of Python.

- **Allowed:** literals, names, arithmetic, comparisons, `and` / `or` / `not`, `x if c else y`, indexing and slicing,
  list / tuple / dict literals, calls of the functions below, and the string methods `endswith`, `startswith`, `replace`,
  `strip`, `rstrip`, `lstrip`, `lower`, `upper`, `split`, `join`, `isdigit`, `isupper`, `islower`, `get`, `count`,
  `partition`, `rsplit` and `format`.
- **Refused when the rulebook loads:** imports, any other attribute, names starting with `__`, comprehensions, lambdas and
  assignment.
- **Names** resolve in this order: `let` names, then functions, then the fields of the value. A missing field is None. A
  field that has a function's name (`year`, `scale`, `unit`) is read as `spec["year"]`.

Functions available to every expression:

| Group | Functions |
|---|---|
| Generic | `int` `float` `str` `len` `abs` `round` `min` `max` `list` `dict` `tuple` `bool` `sorted` `divmod`, `is_int(x)`, `join(parts, sep=" ")` (skips empty parts), `merge(a, b)`, `without(d, *keys)`, `fail(message)`, `re_sub(pattern, repl, s)`, `matches(pattern, s)`, `fullmatch(pattern, s)`, `pieces(pattern, s)`, `lengths(parts)` |
| Readers | the language's `numerals` and `functions` modules; `month_name(mo)`, `weekday_name(wd)`, `currency_words(code)`, `scale_word(sc)`, `unit_word(u, plural)`, `per_unit_word(u)`, `amount_unit_word(u)`, `name_form(key)`, `term(name)` (a spoken word), `read(spec)` (the whole reading of a nested value), `use(reader, ...)` (another reader of this language), `reader_of(lang, reader)`, `extended(spec)`, `spell_code(s, groups)`, `say_handle(s)` |
| Parse rules | `month_number(word)`, `english_month(word)`, `scale_multiplier(word)`, `parse(kind, text)`, `parse_strict(kind, text)`, `parse_extended(kind, text)`, `stage(kind, name, text)`, `number_value(text)`, `STOP` |

The engine-side code of these functions is `frontend/common/reading/rulebook/helpers.py` (expressions: `rulebook/expr.py`).

## The Python fallback

Some rules are clearer in Python. There are three places for them, from smallest to largest:

1. **A helper function** in `<code>/functions.py`, declared with `functions(...)` and called from an expression. Tamil
   uses one for decimal arithmetic on scaled amounts (`whole_scaled`).
2. **A resolver**: a whole reader or parse rule in Python, declared with `resolver="module:function"`. The money parsers,
   for example, are resolvers in `tags/money.py`.
3. **A hook** in `<code>/context.py`, for a change that needs the words around a fact. Hindi ordinal agreement is one.

A resolver keeps its rule id, and its results appear in the trace like any declared rule.
`python -m frontend.common.reading.rulebook.report` lists what is declared and what is Python, class by class.

## Generating rows with loops

```python
UNITS = {"kg": "किलो", "g": "ग्राम", "km": "किलोमीटर"}
for written, said in UNITS.items():
    parse_rule(kind = "NUM", stage = "more", id = "num.unit_" + written, order = 31, on = "ascii",
               match = r"(<<num>>)\s*" + written, value = '{"type": "num", "n": number_value(g1), "unit": "%s"}' % written)

def fy_rule(prefix, order):        # a function that declares a rule: call it once per prefix
    parse_rule(kind = "DATE", stage = "pre", id = "date.fy_" + prefix.lower(), order = order, on = "native",
               match = prefix + r"\s*((?:19|20)\d{2})-(\d{2})",
               value = '{"type": "date", "d": None, "mo": None, "y": int(g1), "to_y": int(g1) // 100 * 100 + int(g2), "year": True}')
```

Put a helper used by several files in `lib/` and `load("//lib/shapes.star", "MONTH_WORD", "date_value")` it.

## Building and caching

`rulebook()` evaluates the rule files once per process. It caches the result as JSON under `outputs/rulebook/`, keyed by a
hash of every file in this folder. Evaluating needs the `starlark-pyo3` package (`pip install -e '.[frontend]'`). A machine
without it can load a cached rulebook built from the same files. `python -c "from frontend.common.reading.rulebook.loader
import build; build(use_cache=False)"` rebuilds from source and reports the first error with its file.
