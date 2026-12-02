# scorer_audit results

Pre-audit scorer: `f13a734`. Renderer: regex frontend, gold tags, FAKE=1 (no models). All numbers are % of facts unless said.

## 1. Fact accuracy of regex@decode under each scorer

`before` = the scorer AND the gold as they were at `BASE` (the review's 82.2 %, give or take 2 rows). `old scorer, new gold` = what the gold edits alone (source words kept in ranges, UPI handles spelled, thin lists patched) are worth. `new scorer (headline)` = spelling folds only (`text.CONVENTIONS = False`, RANGE strict) on the new gold.
`+conventions` = also UPI-handle spellings, `a m` = `am`, and RANGE connectors/units/month position (NOT the headline: a judgement, switch `text.CONVENTIONS`).
`value` = the fact's value is said, whatever the wording (`fact_said`; blank where it cannot judge, EMAIL excluded).

| split | pair | n | before | old scorer, new gold | new scorer (headline) | +conventions | value (n judged) |
|---|---|---|---|---|---|---|---|
| test | all | 865 | 82.3 | 87.1 | 91.6 | 94.6 | 99.2 (740) |
| test | hi-en | 472 | 89.4 | 94.5 | 95.1 | 95.6 | 99.5 (416) |
| test | ta-en | 393 | 73.8 | 78.1 | 87.3 | 93.4 | 98.8 (324) |
| validation | all | 1995 | 83.3 | 88.0 | 92.0 | 94.6 | 99.2 (1726) |
| validation | hi-en | 1067 | 91.0 | 95.2 | 95.4 | 96.7 | 99.8 (950) |
| validation | ta-en | 928 | 74.5 | 79.7 | 88.0 | 92.1 | 98.6 (776) |

test, by class (before -> shipped):

| class | n | before | now |
|---|---|---|---|
| DATETIME | 198 | 83.8 | 93.9 |
| EMAIL | 95 | 64.2 | 93.7 |
| ID | 210 | 97.6 | 97.6 |
| MONEY | 170 | 81.8 | 88.8 |
| PHONE | 99 | 100.0 | 100.0 |
| RANGE | 93 | 45.2 | 66.7 |

## 2. Controls

### 2a. Nothing right became wrong (facts AND others, headline scorer); `raw` and `oracle` do not move

| split | system | n | before | now | right -> wrong |
|---|---|---|---|---|---|
| test | regex | 1620 | 72.7 | 78.7 | 0 |
| test | oracle (gold spoken text) | 1620 | 98.5 | 99.1 | 0 |
| test | raw (input unchanged) | 1620 | 0.6 | 0.7 | 0 |
| validation | regex | 3706 | 73.7 | 79.5 | 3 |
| validation | oracle (gold spoken text) | 3706 | 98.7 | 99.4 | 0 |
| validation | raw (input unchanged) | 3706 | 1.0 | 1.0 | 4 |

### 2b. Wrong-fact control (strict scorer)

Fact A's accepted readings against the spoken text of a *different* fact B of the same class and pair (different value and surface). An accept is a wrong value passing (or A's words legitimately inside B's: a year inside a date).

| class | trials | accepts before | accepts now |
|---|---|---|---|
| DATETIME | 39366 | 148 | 132 |
| EMAIL | 18622 | 0 | 0 |
| ID | 42294 | 18 | 18 |
| MONEY | 33139 | 217 | 200 |
| PHONE | 19032 | 20 | 20 |
| RANGE | 17860 | 9 | 10 |

total 170313 trials: before 412, now 380. Accepts that are new (14):

- hi-en RANGE: `4-5` accepted inside the text of `4-5 days` (चार से पाँच दिन)
- ta-en DATETIME: `2026` accepted inside the text of `1st Nov 2026` (நவம்பர் ஒன்றாம் தேதி இரண்டாயிரத்து இருபத்தாறு)
- ta-en DATETIME: `2026` accepted inside the text of `14th Aug 2026` (ஆகஸ்ட் பதினான்காம் தேதி இரண்டாயிரத்து இருபத்தாறு)
- ta-en DATETIME: `2026` accepted inside the text of `12/03/2026` (மார்ச் பன்னிரண்டு இரண்டாயிரத்து இருபத்தாறு)
- ta-en DATETIME: `2026` accepted inside the text of `07-12-26` (டிசம்பர் ஏழாம் தேதி இரண்டாயிரத்து இருபத்தாறு)
- ta-en DATETIME: `2026` accepted inside the text of `25/10/2026` (இருபத்தைந்து அக்டோபர் இரண்டாயிரத்து இருபத்தாறு)
- ta-en DATETIME: `2026` accepted inside the text of `7th Jul 2026` (ஜூலை ஏழாம் தேதி இரண்டாயிரத்து இருபத்தாறு)
- ta-en MONEY: `ரூ.999` accepted inside the text of `₹49,999` (நாற்பத்தொன்பதாயிரத்து தொள்ளாயிரத்து தொண்ணூற்று ஒன்பது ரூபாய்)
- ta-en MONEY: `ரூ.999` accepted inside the text of `ரூ.8999` (எட்டாயிரத்து தொள்ளாயிரத்து தொண்ணூற்று ஒன்பது ரூபாய்)
- ta-en MONEY: `ரூ.999` accepted inside the text of `ரூ.4999` (நான்காயிரத்து தொள்ளாயிரத்து தொண்ணூற்று ஒன்பது ரூபாய்)
- ta-en MONEY: `₹99` accepted inside the text of `ரூ.8999` (எட்டாயிரத்து தொள்ளாயிரத்து தொண்ணூற்று ஒன்பது ரூபாய்)
- ta-en MONEY: `₹99` accepted inside the text of `₹499.00` (நானூற்று தொண்ணூற்று ஒன்பது ரூபாய்)
- ta-en MONEY: `₹99` accepted inside the text of `₹49,999` (நாற்பத்தொன்பதாயிரத்து தொள்ளாயிரத்து தொண்ணூற்று ஒன்பது ரூபாய்)
- ta-en MONEY: `₹99` accepted inside the text of `ரூ.499` (நானூற்று தொண்ணூற்று ஒன்பது ரூபாய்)

### 2c. Wrong-fact control (value scorer)

61211 trials, 296 accepts (0.5 %). Many are the same value under another surface (`₹5K` vs `5000 rupees`). EMAIL is left out of the value column: on this control it accepted 3.9 % (it matches the first four letters of the name).

| class | trials | accepts |
|---|---|---|
| DATETIME | 15140 | 108 |
| ID | 17632 | 134 |
| MONEY | 13398 | 24 |
| PHONE | 7921 | 11 |
| RANGE | 7120 | 19 |

### 2d. The gold spoken text must pass the value scorer

| split | facts judged | gold text rejected | share |
|---|---|---|---|
| test | 740 | 9 | 1.2 % |

test, the ones still rejected: ID `YB20240516-123`; MONEY `10 Rs`; ID `*121*2#`; DATETIME `10.15`; DATETIME `2:45 மணிக்கு`; DATETIME `6:45AM`; DATETIME `21/01`; DATETIME `21/01`; DATETIME `21st Sep`

| validation | 1726 | 16 | 0.9 % |
## 3. What is left (test, strict, shipped scorer)

| class | misses |
|---|---|
| DATETIME | 12 (value says right: 9, wrong: 0, not judged: 3) |
| EMAIL | 6 (value says right: 0, wrong: 0, not judged: 6) |
| ID | 5 (value says right: 4, wrong: 1, not judged: 0) |
| MONEY | 19 (value says right: 13, wrong: 1, not judged: 5) |
| RANGE | 31 (value says right: 27, wrong: 3, not judged: 1) |

total 73 of 865. Hand classification of these is in README.md.

## 4. The dataset (`eval/data/clean/final.jsonl`)

1706 rows. Problems found: facts: duplicate reading = 1, others: duplicate reading = 1.
Identical texts in both splits: 0.
Facts whose surface needs no verbalisation: .

### Tags: v3e token tags vs the audited spans

The bench's `gold_labels` take the class from the spans where a token is in one, so a gold-tag tagger score is the gold scored against itself (99.9 %). The independent check is this: does the v3e token-tag run over a span contain the span's audited class?

| group | class | spans | agree |
|---|---|---|---|
| facts | DATETIME | 660 | 98.9 % |
| facts | EMAIL | 313 | 98.7 % |
| facts | ID | 707 | 98.9 % |
| facts | MONEY | 559 | 97.7 % |
| facts | PHONE | 320 | 99.7 % |
| facts | RANGE | 301 | 46.5 % |
| others | ABBREVIATION | 577 | 27.0 % |
| others | CARDINAL | 242 | 68.2 % |
| others | FRACTION | 284 | 69.4 % |
| others | ID | 175 | 49.1 % |
| others | LETTERS | 378 | 80.7 % |
| others | MEASURE | 274 | 97.8 % |
| others | ORDINAL | 274 | 88.0 % |
