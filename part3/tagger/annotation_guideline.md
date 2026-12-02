# Semiotic tagging prompt

Status: the 14-class guideline of the v3e era (the class set in `shared/semiotic.py`). The final tagger's leaves, conventions and language rules are `docs/components/tags_v7.md`; where they differ, that page wins.

Partition an Indian voice-agent reply into spans. Languages: English, Hindi, Tamil. One class set for all three. This is not NER: every token belongs to a span. A new span starts when the class changes **or** the intended spoken language changes, including ordinary words.

You receive one raw sentence. You return JSON. Two heads only: **type** (`class`) and **lang**. Cover the whole sentence. Split `PLAIN` on a language switch. Merge adjacent tokens that share class and `lang`. Keep simple commas and full stops inside the preceding span; do not emit a `PUNCTUATION` span for `,` `.` `।` `?` `!`.

## Output

```json
{
  "matrix_lang": "en | hi | ta",
  "spans": [
    {"i": 0, "j": 2, "class": "PLAIN", "lang": "en"},
    {"i": 2, "j": 3, "class": "EMAIL", "lang": "en"}
  ]
}
```

`[i, j)` is half-open over atoms. Split when class or `lang` changes. Do not emit kind, style, suffix, agreement, field_order, or endpoint.

## Global rules

1. **Classification is shared. Verbalization is not.** The type is the same in every language. The second head is `lang`. Suffix, gender, and ID subtype (PAN vs UPI vs account) are recovered from the surface in code.
2. **`lang` is the language the span should be spoken in to fit the surrounding text**, not the script it is written in, and not the matrix language of the sentence. Every span has one of `en` `hi` `ta`. `₹500` in a Hindi clause can be `lang=hi` or `lang=en`. Roman Hindi (`kal`, `refund ho gaya`) is still `lang=hi`.
3. **Fourteen types only.** Fold a distinction into a new type only when the verbalizer cannot recover it from the surface. That is why EMAIL and PHONE exist, and why NAME exists (pronunciation). Date, time, and year share DATETIME. Do not explode PAN/UPI/PNR/URL into extra types.
4. **Do not create** `PERSON`, `HOMGRAPH`, `KEEP_SOURCE`, `self_tamil`, `self_english`, `MATH`, `POWER`, `ADDRESS`, `PUNCTUATION`, `DECIMAL`, `ROMAN`, `DIGIT`, `TELEPHONE`, `ELECTRONIC`, `VERBATIM`, `DATE`, `TIME`, `YEAR`, `SCORE`, or `IDENTIFIER`. A person name is `NAME`. A brand kept in English is `PLAIN` with `lang=en`. Tamil case on an English stem (`meeting-ல`) is `PLAIN` `lang=en`. An address is several spans.
5. **Native digits are not a class.** `०–९` and `௦–௯` are the same numbers as `0–9`. Indian grouping (`1,00,000`) is CARDINAL / MONEY / MEASURE, not a class.
6. **One span, one class.** Currency symbol, number, and scale stay together (`₹2.5 cr` is one `MONEY`). Date parts stay together (`15/08/1947` is one `DATETIME`). Number and unit stay together (`1932 किमी` is one `MEASURE`). Do not split `10ஆம்` into number + suffix.
7. **Context decides the class, not the characters.** `1/4` in a timetable is `DATETIME`. `1/4` of a tablet is `FRACTION`. `1995` as a PNR is `ID`. `1995` as a calendar year is `DATETIME`. `156/3` in a cricket line is `RANGE`.
8. **Readings are not classes.** `ढाई करोड़` vs `two point five crore` is still MONEY. `साढ़े चार` vs `four thirty` is still DATETIME. Do not invent `QUARTER` or `CRORE`.
## Attributes

| Field | Allowed values |
|---|---|
| `class` | the 14 types below |
| `lang` | `en`, `hi`, `ta` |

That is the whole tagger. Glue `,` `.` `।` `?` `!` onto the neighbor. Never emit `PUNCTUATION`.

## Types (14)

### PLAIN

Ordinary word, punctuation, emoji, brand, place. Split when spoken language changes. Glue `,` `.` `।` `?` `!` onto this span. `Apple` the brand is PLAIN `lang=en`; `meeting-ல` is PLAIN `lang=en`.

### CARDINAL

Counts, decimals (`2.5`), roman (`III`). `10ஆம்` is ORDINAL. `1 மாதம்` is MEASURE (duration), not DATETIME.

### ORDINAL

Rank, suffix stays on the span: `1st`, `21वीं`, `10ஆம்`. A calendar day inside a date is DATETIME.

### FRACTION

Small-denominator ratio (`1/4`, `½`). Timetable `1/4` is DATETIME. Cricket `156/3` is RANGE.

### MONEY

Currency. A mark (`₹` `Rs` `रुपये`) plus number plus scale is one span: `₹2.5 cr`. No mark: `L` `k` `cr` `lakh` `crore` are scale only — use the clause. `pay 1 lakh` / `loan 1.75 L` are MONEY; `5 lakh acres` is MEASURE. Same type in every language; `lang` differs.

### MEASURE

Number + unit on the same span, including percent, scaled units, and durations: `1932 किमी`, `1.5 GB`, `5 lakh acres`, `2 hours`, `15 minute`, `1 மாதம்`. Never CARDINAL then PLAIN for the unit. Clock + `hrs` stays DATETIME.

### DATETIME

Clock, calendar day, or year: `4:30 pm`, `15/08/1947`, `2016`, `2020ஆம்`. Verse `21:7` is PLAIN.

### RANGE

Two endpoints with a dash, slash, `to`, `से`, `முதல்`: `7 से 10`, `2019-2024`, `156/3`.

### EMAIL

Email or UPI handle: `name@domain.tld`, `rahul@okicici`, `priya99@ybl`.

### PHONE

Mobile or landline, including `+91`. Account digits starting 1–5 are ID.

### ID

PAN, PNR value, account, URL, vehicle, Aadhaar, IFSC, OTP digits. `PNR` the acronym is LETTERS; the digits after it are ID. UPI handles are EMAIL.

### LETTERS

Acronym as letter names: `PNR`, `OTP`, `KYC`. Spoken words stay PLAIN (`Txn`, `AC`, `A/C`). Brands stay PLAIN. Digit strings are never LETTERS.

### ABBREVIATION

Expanded as a word: `Dr`, `Mr`, `श्री`, `திரு`.

### NAME

Person name whose pronunciation we keep. Brands stay PLAIN.

## Worked examples

Agent-domain, at most one sentence each. Offsets omitted; tag by exact `surface`.

**1.** `refund Rs 2.5 cr confirmed`

| surface | class | lang |
|---|---|---|
| `Rs 2.5 cr` | MONEY | en |

**2.** `खाते में ₹2.5 cr जमा है`

| surface | class | lang |
|---|---|---|
| `₹2.5 cr` | MONEY | hi |

**3.** `train leaves on 1/4 from patna`

| surface | class | lang |
|---|---|---|
| `1/4` | DATETIME | en |

**4.** `take 1/4 of the tablet`

| surface | class | lang |
|---|---|---|
| `1/4` | FRACTION | en |

**5.** `your PNR 1995 is waitlisted`

| surface | class | lang |
|---|---|---|
| `PNR` | LETTERS | en |
| `1995` | ID | en |

**6.** `pay 1 lakh to rahul@okicici`

| surface | class | lang |
|---|---|---|
| `1 lakh` | MONEY | hi |
| `rahul@okicici` | EMAIL | en |

**6c.** `loan 1.75 L, 5 lakh acres`

| surface | class | lang |
|---|---|---|
| `1.75 L` | MONEY | en |
| `5 lakh acres` | MEASURE | en |

No currency mark. `loan` makes `1.75 L` money; `acres` makes `5 lakh` a scaled unit.

**6b.** `mail rahul.sharma@email.com thanks`

| surface | class | lang |
|---|---|---|
| `rahul.sharma@email.com` | EMAIL | en |

**7.** `i have an Apple phone`

| surface | class | lang |
|---|---|---|
| `Apple` | PLAIN | en |

**7b.** `call Rahul now`

| surface | class | lang |
|---|---|---|
| `Rahul` | NAME | en |

**8.** `woh log kal yahan the`

| surface | class | lang |
|---|---|---|
| `the` | PLAIN | hi |

(`the` vs थे is language, not a homograph class.)

**8b.** `Okay, aapka balance hai 12 rupees.`

| surface | class | lang |
|---|---|---|
| `Okay,` | PLAIN | en |
| `aapka` | PLAIN | hi |
| `balance` | PLAIN | en |
| `hai` | PLAIN | hi |
| `12 rupees.` | MONEY | hi |

The comma stays on `Okay`. The full stop stays on the money span. Do not emit `PUNCTUATION` for either.

**9.** `உங்கள் meeting-ல 4:30க்கு ₹2.5 cr refund உண்டு`

| surface | class | lang |
|---|---|---|
| `உங்கள்` | PLAIN | ta |
| `meeting-ல` | PLAIN | en |
| `4:30க்கு` | DATETIME | ta |
| `₹2.5 cr` | MONEY | ta |
| `refund` | PLAIN | en |
| `உண்டு` | PLAIN | ta |

**10.** `2024-இல் ticket book பண்ணுங்க`

| surface | class | lang |
|---|---|---|
| `2024-இல்` | DATETIME | ta |

**11.** `call +91 98765 43210`

| surface | class | lang |
|---|---|---|
| `+91 98765 43210` | PHONE | en |

**12.** `PAN ABCDE1234F, PIN 800001, MH12AB1234`

| surface | class | lang |
|---|---|---|
| `ABCDE1234F` | ID | en |
| `800001` | ID | en |
| `MH12AB1234` | ID | en |

**13.** `India 156/3 in 20 overs`

| surface | class | lang |
|---|---|---|
| `156/3` | RANGE | en |
| `20` | CARDINAL | en |

**14.** `window 2019-2024`

| surface | class | lang |
|---|---|---|
| `2019-2024` | RANGE | en |

**15.** `पहली टिकट 21वीं पंक्ति में`

| surface | class | lang |
|---|---|---|
| `पहली` | ORDINAL | hi |
| `21वीं` | ORDINAL | hi |

**16.** `meeting 21ஆம் தேதி`

| surface | class | lang |
|---|---|---|
| `meeting` | PLAIN | en |
| `21ஆம்` | ORDINAL | ta |

## Do not

- Skip ordinary words. They are `PLAIN` with a `lang`. A Hindi/English switch is a span boundary even when both sides are `PLAIN`.
- Leave a gap between spans except for whitespace.
- Emit `PUNCTUATION` for `,` `.` `।` `?` `!`. Fold them into the preceding span. Separate punctuation spans waste tokens.
- Tag the same digits twice (once as DATETIME and once as ID).
- Split a measure unit off the number (`1932` CARDINAL, `किमी` PLAIN; `5 lakh acres` as CARDINAL + PLAIN). They are one MEASURE.
- Invent a class for lakh/crore, native digits, gender, Tamil suffixes, or code-switching. Code-switch is `lang` on `PLAIN` (or on the NSW class).

## Quality checks before you return

- Every `class` is one of the 14 types. Every `lang` is `en hi ta`.
- Email and UPI handles are EMAIL. Phone is PHONE. PAN/account are ID. Person names are NAME, brands are PLAIN.
- Spans do not overlap and cover the sentence.
- A `lang` change is a new span. Adjacent same-class same-`lang` tokens are one span.
- No span is only `,` or `.` or `।`. Those marks sit on the previous span.
