# source_reader: literal MONEY reader (opt-in)

**Question.** Does a literal reader for MONEY spans that already carry native words (`1986.80 करोड़ रुपए`, `778 ரூபாய்க்கு`) read
better than the regex AMT reader? It copies the native words, says every decimal digit, never invents a currency, and abstains
(None -> the regex reader runs) on symbols, Latin abbreviations, malformed grouping, leading zeros, a final full stop.

**Origin.** `origin/member_c-retrieval-research:frontend/retrieval/{source_reader,constraints}.py` + its tests. Live code is
`frontend/regex_based/tags/source_money.py` (layering test forbids importing an experiments folder); `constraints.py` here is the
copied literal guard (not used at runtime); tests in `tests/`.

**Switch.** `RIME_SOURCE_READER=1` (route.py `_source_money`, MONEY spans only; first token takes the whole reading, the rest
become empty). Unset: byte-identical (run_all 397 + 164).

**Inputs / criterion.** eval validation, V2 tagger labels (`outputs/holy/v5_val_base`), `python -m
frontend.experiments.plain_fixes_ablation.run_table --arms source [--labels PATH]`. Adopt if facts do not drop and hand-read
changes are better spoken form.

## Result (validation, 2026-11-19, V2 labels)

| arm | decode facts / names / others | e2e facts / names / others |
|---|---|---|
| off | 95.6 / 90.8 / 88.7 | 93.9 / 90.6 / 75.3 |
| on  | 95.6 / 90.8 / 88.7 | 93.9 / 90.6 / 75.3 |

No score moves: only 6 of 1,187 replies (about 13 MONEY spans) differ, and the strict scorer accepts both readings.

**Hand read of all 13 changed spans.** Better (5): `778 ரூபாய்க்கு` and `775 ரூபாய்க்கு` (regex said "ரூபாய் ரூபாய்க்கு", a doubled
word), `44.98 லட்சம்` (regex invented ரூபாய்), `11 करोड़ तक` (regex invented रुपये), `"25.000 யூரோக்களுக்கு` (regex: "twenty-five
ரூபாய் யூரோ", garbage; source reads "point zero zero zero", still not the likely 25,000). Worse (1): `3.5 करोड़` -> "तीन दशमलव
पाँच" where the regex says the idiomatic "साढ़े तीन". Neutral (7): `1986.80` -> "...आठ शून्य" (faithful, regex dropped the 0), रुपए vs रुपये
spelling, `2,018 रुपए`. Verdict: a small, safe gain that fixes the regex reader's Tamil doubled-currency and invented-currency
bugs; it covers little (a MONEY span already written with native words) and loses "साढ़े". Better fixed in the regex AMT reader
(do not append a currency word when the span has one or none was written; keep साढ़े) than adopted as a second path.

## Follow-up: fixed in the regex AMT reader (2026-11-19)

The three bugs above are fixed in `frontend/regex_based` instead of adopting the second path (golden tests: `tests/test_money_currency.py`):
a currency word the reply writes after the number (inflected, Latin or foreign) turns the number into a plain NUM (`route._currency_follows`,
`money.is_currency_word`; a European `25.000` before it is said as 25,000); a scale word with no currency written is marked `bare`
(`money.mark_bare`, set in `render.py`) and gets no rupees (`3.5 करोड़` stays "साढ़े तीन करोड़"). Validation: facts / names / others unchanged
(decode 95.6 / 90.8 / 88.7, e2e 93.9 / 90.6 / 75.3), numbers control 99.5 -> 99.4 (`44.98 லட்சம்`, said without ரூபாய், is correct but not in the strict list).
