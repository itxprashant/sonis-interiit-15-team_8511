# Regex rulebook: what comes next (plan, 2026-11-27)

The rulebook (`frontend/regex_based/rules/`, format in its `README.md`) now holds every language and written shape of the
regex renderer, with byte-identical output to `origin/main` (`frontend/experiments/rulebook_parity/`). This plan lists the
work that follows, in order. Nothing here is started.

## 1. Connect the questionnaire bank

A proposal for the questionnaire's structure exists but is not settled yet. Whatever its final shape, its answers land in
the rulebook in these places:

| Bank content | Rulebook place |
|---|---|
| Identity and pair decisions (script, digits, full stop, untagged facts, codes) | `language(...)` in `rules/<code>/language.star` |
| Function words (range joiner, minus, percent, per annum, currency) | `words = {...}` in the same file |
| How a value is said (amounts, clock times, dates, fractions ...) | `reader(...)` cases in `rules/<code>/<CLASS>.star` |
| How people write a class (endings, clock words, currency words) | `cue(...)` lines in the same files |
| Written examples with their values | `examples=` of parse rules, and golden cases for readers |

Two format changes make the bank the source of truth:

1. **Examples on reader cases**, with ids of bank entries (`examples=["bank:money/0042"]`). The test that already parses
   every parse-rule example would also read every reader example, so each bank entry is a test.
2. **Bank ids in the trace.** Every fact already lists the rule ids behind it; with bank ids on rules, a wrong span leads
   to the bank entries that justified the rule.

Updating the rules from a changed bank, cheapest first (the earlier design note): re-evaluate the rulebook (no model); fill
a lexicon gap by adding the unknown token to the cue key whose slot it sits in (no model); generalise a parse rule from
aligned examples (no model); propose a rule with a model only for what is left, gated by the whole bank's examples.

## 2. Test the format on a new language with well-defined rules

Goal: add a language through the rulebook alone, the way `docs/components/regex_new_language.md` describes. Count every place where
the engine had to change. Each such place is a gap in the format.

Pick a language that stresses the format where Hindi and Tamil do not:

- **Marathi** shares Devanagari with Hindi. The registry assumes one script per language (script -> language in
  `languages.script_of_char`, `route.word_lang`). Marathi tests whether two languages can share a script.
- **A language with a published normalisation grammar** (for example German or Spanish, both in NVIDIA NeMo's text
  normalisation grammars) gives an outside reference to score against. German also has gender and case on ordinals
  (like Hindi) and compound number words.

Criterion: the new language's readings agree with the reference grammar on a fixed set of written facts, and Hindi,
English and Tamil output stays byte-identical (the parity experiment).

## 3. Engine work the format still needs

1. **Declarative numerals.** Number words are a Python module per language today (`verbalisers/`). A `numerals(...)` rule
   kind for grouped decimal systems (units table, tens rule, group words with their sizes) would cover Hindi and English
   and let most new languages skip Python. Tamil keeps its module for sandhi.
2. **The remaining Python parsers.** Foreign currencies, compound and range amounts, clock times with native words and
   time ranges, weekdays, two-date spans and URLs are resolvers (`python -m frontend.regex_based.rulebook.report` lists them). Declared rules alone read
   93.3% of eval facts today; the rest need these.
3. **Accepted readings per language.** The scorer's `accepted*` lists still name Hindi, English and Tamil forms one by one.
4. **The overlapping cue lists** (six currency lists, two clock-word lists): merge them as one measured change, reviewing
   every eval render that moves.
5. **Rule ids on the routing decisions** (`route.reader_kinds`, the span cutting), which are still engine code.
