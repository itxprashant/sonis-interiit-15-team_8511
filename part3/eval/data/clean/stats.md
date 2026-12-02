# eval set stats

| slice | pair | validation | test | failed | flagged |
|---|---|---|---|---|---|
| real | hi-en | 101 | 38 | 0 | 0 |
| real | ta-en | 62 | 28 | 0 | 0 |
| legacy | hi-en | 60 | 28 | 0 | 0 |
| legacy | ta-en | 50 | 19 | 0 | 0 |
| grid | hi-en | 99 | 45 | 0 | 0 |
| grid | ta-en | 110 | 51 | 0 | 0 |
| trap | hi-en | 81 | 35 | 0 | 0 |
| trap | ta-en | 74 | 34 | 0 | 0 |
| abbr | hi-en | 51 | 22 | 0 | 0 |
| abbr | ta-en | 50 | 20 | 0 | 0 |
| balance | hi-en | 222 | 96 | 0 | 0 |
| balance | ta-en | 227 | 95 | 0 | 0 |

## diversity (distinct word trigrams / all trigrams; top openers)

- real hi-en: distinct-3 0.93; openers [('यह ट्रेन', 15), ('mera account', 6), ('okay, i', 5)]
- real ta-en: distinct-3 0.99; openers [('"மக்காச்சோளம்" (ஒரு-2),', 1), ('நீங்கள் இந்தியா', 1), ('விற்றுமுதல் zao', 1)]
- legacy hi-en: distinct-3 0.97; openers [('aapke account', 2), ('aapki flight', 2), ('aapke vehicle', 2)]
- legacy ta-en: distinct-3 0.99; openers [('உங்க bike', 3), ('உங்க order', 2), ('account xxxx4521-ல', 1)]
- grid hi-en: distinct-3 0.94; openers [('sorry for', 4), ('ji bilkul,', 4), ('sir, sorry', 3)]
- grid ta-en: distinct-3 0.97; openers [('madam prof.', 3), ('உங்க card', 2), ('sir, dr.', 2)]
- trap hi-en: distinct-3 0.93; openers [('haan ji,', 7), ('sorry for', 4), ('ji bilkul,', 4)]
- trap ta-en: distinct-3 0.97; openers [('நல்ல செய்தி,', 4), ('மன்னிக்கவும், உங்க', 4), ('சரி, உங்க', 3)]
- abbr hi-en: distinct-3 0.97; openers [('abhi aapka', 3), ('kya main', 3), ('bad news', 3)]
- abbr ta-en: distinct-3 0.99; openers [('சரி, உங்க', 2), ('உடனே payment', 2), ('sir dr.', 2)]
- balance hi-en: distinct-3 0.89; openers [('sir, aapka', 12), ('ji bilkul,', 10), ('haan ji,', 9)]
- balance ta-en: distinct-3 0.94; openers [('இன்னைக்கு உங்க', 11), ('சரி, உங்க', 9), ('sir, உங்க', 9)]

## facts per class

- hi-en DATETIME: 364
- hi-en EMAIL: 155
- hi-en ID: 366
- hi-en MONEY: 318
- hi-en PHONE: 174
- hi-en RANGE: 151
- ta-en DATETIME: 287
- ta-en EMAIL: 158
- ta-en ID: 340
- ta-en MONEY: 238
- ta-en PHONE: 143
- ta-en RANGE: 150

## others per kind

- hi-en ABBREVIATION: 282
- hi-en CARDINAL: 121
- hi-en FRACTION: 143
- hi-en ID: 67
- hi-en LETTERS: 166
- hi-en MEASURE: 131
- hi-en ORDINAL: 135
- hi-en PLAIN: 126
- ta-en ABBREVIATION: 291
- ta-en CARDINAL: 122
- ta-en FRACTION: 141
- ta-en ID: 107
- ta-en LETTERS: 204
- ta-en MEASURE: 143
- ta-en ORDINAL: 139
- ta-en PLAIN: 136

## flags

