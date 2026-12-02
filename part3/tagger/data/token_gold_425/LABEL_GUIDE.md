# Token labelling spec v3 (Hindi–English and Tamil–English)

v3 (2026-10-31): gold and LLM labels are the 14 `TAGGER_CLASSES` in `shared/semiotic.py` plus a spoken `lang` head.

One type per token. Tokens come from our pretokenizer (whitespace split; a Tamil/Devanagari suffix glued to Latin
letters or digits becomes its own token: `meeting` + `ல`, `20.10.2026` + `க்குள்ள`). Trailing punctuation is shown
stripped (`hai.` is shown as `hai`) and never changes the label.

The LLM assigns **14 types** and a spoken **`lang`** ∈ `hi,en,ta` on every token (how the span should be read to fit
the surrounding text). Gold stores type in `gold` and lang in `lang`. Previous 13-label gold: `gold/source_v13/eval_set.v13.jsonl`.

## 1. Word types
| Label | Rule |
|---|---|
| `PLAIN` | Words in any language or script, punctuation, emoji, honorifics, places, brands (`Netflix`, `SBI`). Number words spelled in letters (`ek`, `do`, `ஐந்து`, `five`) stay `PLAIN`. |
| `NAME` | A person's given name, surname or nickname, any script (`Meera`, `Nair`, `கோகிலா`, `Thala`). Each token of a full name is `NAME`. |
| `ABBREVIATION` | Only the titles `Mr`, `Mrs`, `Ms`, `Dr`. |
| `LETTERS` | An acronym spoken letter by letter (`OTP`, `PNR`, `KYC`, `IFSC`, `EMI`, `FIR`, `AWB`, `UPI`, `SMS`, `QR`, `PF`). Spoken words stay `PLAIN` (`Txn` = transaction, `AC` / `A/C` = account or air-con). Brands stay `PLAIN` (`SBI`, `PM Kisan`). The windowed codec marks full-caps Latin tokens `n*` as a LETTERS hint; context decides. |

Honorifics (`ji`, `sir`, `madam`, `அக்கா`, `anna`) and places are `PLAIN`, never `NAME`.

## 2. Fact labels and span boundaries
A fact is a span of one or more tokens. **Every token in the span gets the same label.** First fit this list.

| Label | What | Inside the span | Outside the span |
|---|---|---|---|
| `MONEY` | money | currency mark (`₹ Rs Rs. INR rupees rupaye ரூ. $ USD`), the number, scale word (`lakh lac L crore cr k`), `/-` | what was paid for |
| `MEASURE` | number + unit, including percent, scaled units, and durations | `1.5 GB`, `5kg`, `1932 किमी`, `7.25%`, `5 lakh acres`, `2 hours`, `15 minute`, `20 minutes`, `3 din`, `1 மாதம்` | clock + `hrs` (`16:30 hrs` is `DATETIME`); a month or year word alone |
| `DATETIME` | date, clock, or year | `15 Nov`, `5th Nov`, `15th March 2027`, `15/08/2025`, `2016`, `4:30`, `6 pm`, `9 baje`, `16:30 hrs`, `7 மணிக்கு`, `1985` | durations (`20 minutes`, `2 hrs` are `MEASURE`); weekdays and a month alone; period words (`raat 1 baje` → `PLAIN DATETIME DATETIME`) |
| `RANGE` | dash range or score slash | `2-3`, `2001-2006`, `4.9/10`, `156/3` | a range joined by a word (`4 se 7 baje` → `CARDINAL PLAIN DATETIME DATETIME`) |
| `ORDINAL` | rank | `6th`, `3rd`, `21वीं`, `13வது` | a calendar day already inside `DATETIME` |
| `FRACTION` | small-denominator fraction | `1/2`, `3/4`, `½` | ratings (`4.9/10` is `RANGE`) |
| `EMAIL` | email or UPI handle | `meena.k@gmail.com`, `rahul.sharma@oksbi`, `priya99@ybl` | |
| `PHONE` | telephone | `+91 98765 43210` (3 tokens), `1800-103-1906` | account / PNR / OTP digits (`ID`) |
| `ID` | other identifiers | URL, PAN, account, PNR digits, OTP digits, PIN, masked `XXXX4521`, vehicle `MH 12 AB 1234`, codes `OD2847561903` | the word before it (`PNR`, `OTP` are `LETTERS`); seat / platform (`CARDINAL`); UPI handles (`EMAIL`) |
| `CARDINAL` | remaining numbers | counts, ages, seat / floor / platform, `24x7`, `1.5` | digits that belong to money, measure, date, phone, or ID |

Decision rules for numbers:
1. Money context or a currency mark → `MONEY`. Scale (`L` `k` `cr` `lakh` `crore`) is not money by itself: `loan 1.75 L` is `MONEY`, `5 lakh acres` is `MEASURE`.
2. A digit string of **5 or more digits** that is not money or a count → `ID` (or `PHONE` if it is a mobile / toll-free). A **4-digit** number is `DATETIME` if it is a year, `ID` if it is called an OTP/PIN/code.
3. A number glued to letters that form a code (`6E2134` → `ID`). A unit glued to the number (`5kg`) → `MEASURE`.
4. **Ranges.** A range joined by a dash is one span (`₹500-1000`, `4-7 PM`, `10-12 Nov`). A range joined by a word
   (`se`, `to`, `tak`, `முதல்`, `வரை`) is two spans, and the joining word is `PLAIN`.
5. **Two facts side by side** with no word between them are separate spans only if punctuation separates them
   (`PNR 4521873690, seat 23`).
6. **ID vs CARDINAL.** Read digit by digit → `ID` (train, flat, house, pincode, order, ticket, coupon). Said as a
   quantity or position → `CARDINAL` (`seat 23`, `platform 4`, `gate 5`, `token 47`).

## 3. Output format
```
<index> <LABEL> <lang>
```
One line per token, in order, nothing else. Labels: `PLAIN CARDINAL ORDINAL FRACTION MONEY MEASURE DATETIME RANGE EMAIL PHONE ID LETTERS ABBREVIATION NAME`. `lang` ∈ `hi,en,ta`.

## 4. Applied by code afterwards (not by the LLM)
1. **Span repair:** a number tagged `CARDINAL` followed by a month → both `DATETIME`; by `am/pm/baje/மணி…` → both `DATETIME` (`hrs` only after a 24-hour time like `2300 hrs`; `2 hrs` is a duration: `MEASURE`); by a duration or physical unit → `MEASURE`; by `lakh/crore/k/rupees` or preceded by a currency mark → `MONEY`. Digit groups that look like a mobile become `PHONE`.
2. **Spoken language (`lang` ∈ hi,en,ta):** how the span should be read to fit the surrounding text, not the script. Roman Hindi is `hi`. Every token has one.
3. **Validation:** a fact span must parse with our fact parser; if not, the item is flagged for review.
