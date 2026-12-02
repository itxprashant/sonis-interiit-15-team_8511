# Error analysis, e2e on validation (tagger `e2_v5_plus_v1`, renderer at HEAD)

Source: `outputs/tagger_v5/bracket_fix/joined.jsonl` (1187 replies; regex@e2e vs regex@decode per span, matched on id+k). Validation only.
(a) also wrong in decode (gold tags) = renderer/lexicon. (b) right in decode, wrong e2e, `tag_ok` false = tagger. (c) right in decode, wrong e2e, `tag_ok` true = normaliser/xlit/lang/boundary.

## 1. Split of the wrong spans
| group | spans | wrong e2e | (a) renderer | (b) tagger | (c) other effects |
|---|---|---|---|---|---|
| facts | 1995 | 103 (5.2%) | 83 | 7 | 13 |
| others | 1711 | 209 (12.2%) | 155 | 51 | 3 |
| names | 595 | 56 (9.4%) | 54 | 2 | 0 |

Top classes per bucket (wrong spans):
- facts (a): DATETIME 36, MONEY 32, EMAIL 7, RANGE 5, ID 2. (b): DATETIME 3, MONEY/RANGE/ID/EMAIL 1 each. (c): DATETIME 7, ID 2, EMAIL 2, RANGE 2.
- others (a): ID 31, ORDINAL 27, CARDINAL 26, MEASURE 25, ABBREVIATION 19, PLAIN 12, LETTERS 10. (b): ABBREVIATION 17, LETTERS 12, PLAIN 7, CARDINAL 5, ORDINAL 3, FRACTION 3. (c): FRACTION 2, ORDINAL 1.
- Reading: the tagger owns only 7 of 103 fact misses (decode 95.6 -> e2e 94.8 is 0.8 pt). 81 of 83 (a) fact misses and 101 of 155 (a) other misses are lost at the normaliser, not at the tags.

## 2. Bucket (b): tagger errors (58 spans, facts 7 + others 51)
| pattern | n | examples |
|---|---|---|
| abbreviation read as letters or left untagged (units, titles, forms) | 17 | `bps` x4, `H.No.` x2, `KWh`, `YoY`; untagged `Teh.`, `Jn.`, `IST` |
| title abbreviation tagged NAME | 3 | `Sh.`, `Kum.` (gold ABBREVIATION) |
| LETTERS acronym untagged (spoken as a word) | 12 | `EMIs` x3, `SIM` x2, `PIN`, `PAN`, `SpO2`, `pnr`, `GB`->MEASURE |
| symbol glued into a neighbouring span (PLAIN tagged EMAIL/ID/MEASURE/CARDINAL) | 7 | `/`, `+`, `~` |
| mixed number / score split or mislabelled | 8 | `2 1/2`, `1 1/2` -> CARDINAL+MEASURE; `3/5`, `3:1` -> SCORE; `12 LPA`, `BP 130/85` split in two |
| product/model with a number not tagged CARDINAL | 2 | `iPhone 15`, `Redmi Note 13 Pro+` |
| ordinal with letters taken as ID/CARDINAL | 3 | `23RD` x2, `3 ஆவது` |
| facts confused by neighbours | 7 | `1900 hrs` -> MEASURE (x2), `14/01` -> ID, `2025-26` -> ID, `RM2` -> LETTERS, UPI id `8489335636@ybl` -> PHONE, `13306` -> CARDINAL |

## 3. Bucket (a): top renderer patterns (facts + others, 238 spans)
| pattern | n | input -> got -> accepted |
|---|---|---|
| ordinals with a glued suffix or Latin `th/st` (digits left in place, or English word) | 27 | `10वां` -> (digits kept) -> दसवें; `9th` -> ninth -> नौवीं; `8-வது` -> (kept) -> எட்டாவது |
| Tamil numeric dates/times: missing `-ஆம் தேதி`, month-first order, `மணி` forms | 36 (DATETIME, 20 numeric `dd.mm.yyyy`/ISO) | `27.10.2023` -> அக்டோபர் இருபத்தேழு ... -> இருபத்தேழு அக்டோபர் இரண்டாயிரத்து இருபத்தி மூன்று; `22:15` -> रात सवा दस बजे -> रात दस बजकर पंद्रह मिनट |
| money with decimal lakh/crore, or Tamil `ரூ.` prefix glued to digits | 12 + 7 | `₹3.25 cr` -> மூன்று புள்ளி இரண்டு ஐந்து கோடி -> மூன்று கோடியே இருபத்தைந்து லட்சம்; `ரூ.25,409` -> (kept) -> இருபத்தையாயிரத்து ... ரூபாய் |
| unit spoken form (native/short vs accepted long or English) | 25 | `5kg` -> पाँच किलो -> पाँच किलोग्राम; `40Mbps` -> forty MBPS -> forty megabits per second; `85 kWh` -> ...கிலோ வாட் ஹவர் -> eighty five k w h |
| ID/model codes: letters spelled, digits grouped wrong, or not read | 33 | `22K` -> two two K -> twenty two carat; `Section 498A` -> S E C T I O N four nine eight A -> section four ninety eight A; `T20` (kept) -> T twenty |

Smaller: roman numerals `II/VI/XII` left as is (7), `Pan 40`/`BP 130/85` (kept, 19 cardinals), email `-` as "dash" vs "hyphen" and domain spelled `S B I` vs `sbi` (7), Hinglish `do hazaar`, `do ghante` not read (5), dot-grouped TL amounts `780.000.000 TL`.
Caveat: some of these are a choice between accepted readings (e.g. `किलो` vs `किलोग्राम`); the verdict list is narrow, so tuning the lexicon to the list moves the score, not the speech.

## 4. Names flat at 90.6
56 wrong names on validation, all 56 classified (not a sample):
| cause | n | example |
|---|---|---|
| name inside an EMAIL span (gold also tags it EMAIL; renderer says the handle in Latin, the name reading wants native script) | 46 | `rahul` in `rahul.sharma@oksbi` -> "rahul dot sharma at ok s b i"; want `ராகுல்` |
| Tamil-pair name left in Latin (no xlit result) | 5 | `Aarthi`, `Rohini`, `Sasikala`, `Sundari Selvam`, `Chris Chong Chan Fui` |
| tagging: ALL-CAPS Roman Hindi name or `Block B` not tagged, name tagged LETTERS | 4 | `STEVEN SPEIELBERG`, `FRANK ABAGNALE`, `Block B`, `SRI YESES PRINT HOUSE` (spelled letter by letter) |
| other | 1 | `வெண்ணிலா` kept as is (already native; reading not matched) |
- Conclusion: names are flat because 82% of the misses are names in email/UPI handles, which every tagger and gold tag as EMAIL; the fix is a renderer or scoring decision (say the name part natively inside an email, or drop those from the NAME score), not a tagger or xlit gain. Excluding them the name score is ~98.
