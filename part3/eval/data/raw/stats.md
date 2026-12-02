# eval set stats

| slice | pair | midterm | dev | test | failed | flagged |
|---|---|---|---|---|---|---|
| real | hi-en | 0 | 50 | 115 | 4 | 19 |
| real | ta-en | 0 | 53 | 97 | 4 | 51 |
| legacy | hi-en | 18 | 27 | 45 | 0 | 3 |
| legacy | ta-en | 15 | 22 | 38 | 0 | 6 |
| grid | hi-en | 30 | 45 | 75 | 0 | 6 |
| grid | ta-en | 36 | 54 | 89 | 2 | 19 |
| trap | hi-en | 26 | 39 | 65 | 2 | 13 |
| trap | ta-en | 26 | 39 | 64 | 5 | 20 |
| abbr | hi-en | 15 | 22 | 38 | 1 | 2 |
| abbr | ta-en | 15 | 22 | 38 | 2 | 2 |

## diversity (distinct word trigrams / all trigrams; top openers)

- real hi-en: distinct-3 0.93; openers [('यह ट्रेन', 21), ('mera account', 7), ('okay, i', 5)]
- real ta-en: distinct-3 0.99; openers [('com என்ற', 2), ('ஜூன் 8', 2), ('"மக்காச்சோளம்" (ஒரு-2),', 1)]
- legacy hi-en: distinct-3 0.97; openers [('aapke account', 2), ('aapki flight', 2), ('aapke vehicle', 2)]
- legacy ta-en: distinct-3 0.99; openers [('உங்க bike', 3), ('உங்க order', 2), ('account xxxx4521-ல', 1)]
- grid hi-en: distinct-3 0.94; openers [('ji bilkul,', 5), ('sorry for', 4), ('sir, sorry', 3)]
- grid ta-en: distinct-3 0.97; openers [('sorry sir', 3), ('இன்னைக்கு check', 3), ('madam prof.', 3)]
- trap hi-en: distinct-3 0.92; openers [('haan ji,', 8), ('ji bilkul,', 5), ('sorry for', 4)]
- trap ta-en: distinct-3 0.97; openers [('sir, உங்க', 5), ('நல்ல செய்தி,', 4), ('மன்னிக்கவும், உங்க', 4)]
- abbr hi-en: distinct-3 0.97; openers [('abhi aapka', 3), ('kya main', 3), ('bad news', 3)]
- abbr ta-en: distinct-3 0.99; openers [('சரி, உங்க', 2), ('உடனே payment', 2), ('sir dr.', 2)]

## facts per class

- hi-en DATETIME: 379
- hi-en EMAIL: 39
- hi-en ID: 382
- hi-en MONEY: 349
- hi-en PHONE: 123
- hi-en RANGE: 37
- ta-en DATETIME: 332
- ta-en EMAIL: 42
- ta-en ID: 378
- ta-en MONEY: 289
- ta-en PHONE: 95
- ta-en RANGE: 34

## others per kind

- hi-en ABBREV: 252
- hi-en CARDINAL: 32
- hi-en CODE: 102
- hi-en LETTERS: 107
- hi-en MEASURE: 29
- hi-en ORDINAL: 3
- hi-en PRODUCT: 26
- hi-en ROMAN: 11
- hi-en SCORE: 14
- hi-en SYMBOL: 19
- hi-en VERSION: 2
- ta-en ABBREV: 252
- ta-en CARDINAL: 51
- ta-en CODE: 93
- ta-en LETTERS: 132
- ta-en MEASURE: 36
- ta-en ORDINAL: 22
- ta-en PRODUCT: 72
- ta-en ROMAN: 10
- ta-en SCORE: 28
- ta-en SYMBOL: 39
- ta-en VERSION: 4

## flags

- preferred_disputed: 51
- no_official_fact: 49
- preferred_dropped: 42
- few_readings_left: 34
- check_error: 8
- value_vs_parser: 8
- tag_fact_not_in_gold: 2
- check_failed: 2
- abbr_expansion_differs: 2
