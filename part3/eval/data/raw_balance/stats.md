# eval set stats

| slice | pair | dev | test | failed | flagged |
|---|---|---|---|---|---|
| balance | hi-en | 111 | 259 | 3 | 17 |
| balance | ta-en | 111 | 259 | 5 | 24 |

## diversity (distinct word trigrams / all trigrams; top openers)

- balance hi-en: distinct-3 0.88; openers [('ji bilkul,', 13), ('sir, aapka', 13), ('haan ji,', 10)]
- balance ta-en: distinct-3 0.94; openers [('இன்னைக்கு உங்க', 12), ('சரி, உங்க', 11), ('sir, உங்க', 10)]

## facts per class

- hi-en DATETIME: 18
- hi-en EMAIL: 141
- hi-en ID: 8
- hi-en MONEY: 8
- hi-en PHONE: 58
- hi-en RANGE: 139
- ta-en DATETIME: 18
- ta-en EMAIL: 139
- ta-en ID: 4
- ta-en MONEY: 9
- ta-en PHONE: 63
- ta-en RANGE: 140

## others per kind

- hi-en ABBREVIATION: 23
- hi-en CARDINAL: 73
- hi-en FRACTION: 162
- hi-en ID: 10
- hi-en LETTERS: 44
- hi-en MEASURE: 114
- hi-en ORDINAL: 155
- hi-en PLAIN: 149
- ta-en ABBREVIATION: 19
- ta-en CARDINAL: 70
- ta-en FRACTION: 161
- ta-en ID: 12
- ta-en LETTERS: 78
- ta-en MEASURE: 117
- ta-en ORDINAL: 156
- ta-en PLAIN: 149

## flags

- few_readings_left: 18
- preferred_dropped: 17
- preferred_disputed: 15
- check_failed: 5
