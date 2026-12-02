# Final tagger run: labelling conventions (approved 28 Nov)

One rule per form that the gold audit found labelled more than one way. The same sheet drives the relabelling of
training data, dev-R and validation (via `eval/data/clean/patches.jsonl`), the Gemma/Qwen labelling prompt of the
new data pass, and the Sonnet audit of generated data.

Audit: 8 Sonnet readers, every validation row (1,187) and every dev-R row (1,312); test (519) not read.
Findings: `outputs/gold_audit/{val,devr}{1..4}.jsonl` (brief `BRIEF.md`).

| set | rows flagged | tag | edge | missed | spurious | lang | fact | convention | high-confidence |
|---|---|---|---|---|---|---|---|---|---|
| validation | 397 / 1,187 | 141 | 162 | 41 | 53 | 66 | 28 | 43 | 379 of 534 |
| dev-R | 338 / 1,312 | 118 | 61 | 45 | 60 | 26 | 33 | 56 | 246 of 399 |

## A. Two structural mismatches in the validation gold

| # | what | evidence | proposal |
|---|---|---|---|
| A1 | Word-joined ranges (`6 se 8 kg`, `10 am se 3 pm`, `5 to 12%`, `X முதல் Y`) are two spans with a plain joiner (the 14-tag rule); the FACT and v5a say one RANGE including the joiner | ~105 rows, mostly `balance:hi-en` | relabel to one RANGE (patches) |
| A2 | Short forms (`Txn`, `Qty.`, `Rd.`, `S/o`, `Tab.`, `ext.`, `pls`, `A/c` ...) are PLAIN; the 14-tag ABBREVIATION holds titles only | ~60 forms | relabel to SHORT; gold becomes 16-tag, the 14-tag view is derived (`schemes.TO14`) |

Until A1/A2 are fixed the validation "lost at tagger" counts are partly an artefact of the gold.

## B. Conventions (one rule each)

| # | form | seen as | rule |
|---|---|---|---|
| B1 | ordinal before a noun (`31st EMI`, `7th gate`, `10th din`) | ORDINAL / CARDINAL / DATETIME / ID / MEASURE | ORDINAL |
| B2 | day of month (`20th ko`, `Nth tak`, `1ஆம் தேதி`) and `d/m` with a date cue (`1/3 tak`, `5/8 ko`) | DATETIME / ORDINAL / FRACTION | DATETIME. FRACTION only for shares and parts (`1/3 hissa`) |
| B3 | `Dr` debit, `Dr.` Drive, `St.` Street/Saint, `min` minimum, `p.a.`, `FY`, `COD`, `asap`, `pls`/`thx` | TITLE / NAME / LETTERS / PLAIN | SHORT. TITLE only directly before a person's name |
| B4 | `Dr.` with no name after it (`Dr. ne checkup kiya`) | TITLE | SHORT (read "doctor") |
| B5 | institutions, streets, places, brands, works (`St. Joseph's College`, `Palm Grove`, `Sony`, `Antakya`) | NAME / PLAIN | PLAIN. NAME is a person only |
| B6 | common words read as names (`Abhi`, `Khushi`, `Zara`, `prasad`) | NAME | PLAIN, the word's own lang |
| B7 | weekday range (`Mon-Fri`, `Sat-Sun`) | RANGE / DATETIME / PLAIN | RANGE, lang en. A single weekday stays PLAIN |
| B8 | date word or clock word closing a date/range (`tareekh`, `தேதி`, `மணிக்குள்`, `baje`) | inside / outside / own span | inside the span |
| B9 | number word + unit (`do din`, `பத்து min`, `ஒரு மணி நேரம்`) | one span / split / number dropped | one MEASURE incl. the number word |
| B10 | number word alone (`one-ஐ`, `do`) or unit with no number (`ek minute`'s `minute` alone, `கி.மீ.`) | CARDINAL / MEASURE | PLAIN |
| B11 | `h:mm மணி நேரம்`, `2:30 ghante` (duration) | MEASURE / DATETIME | MEASURE |
| B12 | `Nk` | MEASURE / MONEY / CARDINAL | race or distance MEASURE; a count CARDINAL; MONEY only with a currency or money context |
| B13 | `FY 2024-25`, `AY 2026-27`, `FY24`, `Q3 FY25` | ID / RANGE / LETTERS | `FY`/`AY` SHORT; `2024-25` RANGE; `FY24` one DATETIME; `Q3` LETTERS |
| B14 | short dialled numbers (`112`, `1930`, `14567`), 5-5 or 10-digit numbers | ID / CARDINAL / PHONE | PHONE. Account and card numbers stay ID |
| B15 | extension (`ext. 204`) | CARDINAL / ID | `ext.` SHORT, number ID |
| B16 | `UPI ID`, lowercase `upi`/`pnr`/`otp`/`sms`/`id` | ID / LETTERS / PLAIN | LETTERS (each word) |
| B17 | `PIN`, `PAN`, `SIM` (said as a word) | LETTERS / PLAIN | PLAIN (v5a) |
| B18 | dose pattern `1-0-1` | RANGE / CARDINAL / ID | SCORE |
| B19 | mixed number `1 1/2 cup` | split / one span | one span (MEASURE with a unit, else FRACTION) |
| B20 | `x/y` house or plot number | ID / CARDINAL | ID |
| B21 | seat/gate/coach code with a letter (`H7`, `35B`, `B3`) | CARDINAL / ID | ID |
| B22 | number after a document word (`Article 21`, `Form 16`, `Section 138`) vs alphanumeric (`498A`, `3(1)(b)`) | ID / CARDINAL | plain number CARDINAL; with letters or brackets ID |
| B23 | `BHK` (`2 BHK`, `3BHK`) | CARDINAL+PLAIN / ID | `2` CARDINAL + `BHK` LETTERS; glued `3BHK` same split by the reader |
| B24 | `LPA`, `Cr` salary | MEASURE / MONEY | MONEY |
| B25 | lone `@`, lone `ரூ.` | EMAIL / MONEY | PLAIN / SHORT |
| B26 | two facts in one span (date + time, IFSC + account, PAN + Aadhaar) | merged | separate spans |
| B27 | vehicle numbers | split into LETTERS/ID pieces | one ID |

## C. Language (`lang`) rules restated

| # | form | rule |
|---|---|---|
| C1 | English word with a glued Tamil/Hindi suffix (`ticket-ஐ`, `date-க்கு`) | en |
| C2 | time with am/pm/hrs, also with a glued suffix (`7 PM-க்கு`) | en (English clock cue) |
| C3 | time with a native clock word (`4 baje`, `9 மணிக்கு`) | native, whole span |
| C4 | BP / score `x/y` | the surrounding words (v5a rule 3) |
| C5 | Latin TITLE / SHORT | en; native-script short form: native |
| C6 | `main` in `main gate` | en |

## D. Expected readings (FACT) to fix

About 60 flagged: English "and a half" inside Tamil readings, `1 மணிக்கு` read as an ordinal, `3.25 லட்சம்` as "three and a quarter",
wrong numbers (95,521), one Burmese-script word, mixed reading styles. Style choices (Member A, 28 Nov):
- vehicle numbers: **digit by digit** after the letters (`MH 12 AB 1234`: em ech one two ay bee one two three four).
- `x/y` house numbers: **"122 by 79"** (`ID.address`).
- two-digit years (`'26`): **"twenty six"** (the two-digit number, in the reply's language).
- A1 (word-joined ranges) and A2 (short forms SHORT): **approved**; B4 (`Dr.` without a name = SHORT, "doctor"): **approved**.

## E. Order

Full run plan (relabel, clean, augment, train variants A/B): `docs/plans/final_tagger_run.md`.

1. ~~Approve or edit B, C, D.~~ Approved 28 Nov (above).
2. Script applies every high-confidence finding consistent with the sheet; low-confidence ones go to Gemma + Qwen blind relabel, then
   Sonnet reads the disagreements. Validation through `patches.jsonl`; dev-R in place (`eval/data/devr/`); both frontends re-scored.
3. Same rules as a shape-group script over the 144k training rows; Gemma + Qwen relabel flagged groups.
4. Generation pass (briefs follow this sheet).
