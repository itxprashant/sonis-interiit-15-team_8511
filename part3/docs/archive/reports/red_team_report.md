# Hand-written mid-term eval rows: what they test and what they break

Date 2026-11-04. Branch `member_a/tagger-wfst`. Author: Claude (Fable 5.1) with Member A.

## 1. What was asked

The Part 3 mid-term deliverable is 50 agent replies per language pair with accepted readings (PS §4.6, Appendix B). The Gemma
set (`eval_set/data/raw`, 1,218 rows) supplies most of them. This report covers a separate slice of **50 rows written by hand,
with no model in the loop**, meant to be as adversarial as the PS rules allow: at most 40 words, hi-en in Latin script, ta-en in
Tamil script with English in Latin, at least one amount / date / time / ID / name per reply, realistic agent text.

## 2. What exists

| Where | What |
|---|---|
| `eval_set/data/handwritten/final.jsonl` | the 50 rows (25 hi-en, 25 ta-en), same layout as the Gemma set; `slice = midterm_eval`, `source = handwritten_claude`, `trap` = the device, `notes[0]` = what the row tests |
| `eval_set/data/handwritten/midterm.{pair}.{inputs,answers}.jsonl` | PS layout |
| `eval_set/handwritten/rows_pass1..3.py`, `spec.py`, `build.py` | source of truth; `python -m eval_set.handwritten.build` rebuilds and checks |
| `experiments/midterm_eval_attack/` | the two attack harnesses and their results |

Totals: 206 official facts (MONEY 69, DATETIME 67, ID 42, PHONE 21, RANGE 4, EMAIL 3), 21 to 35 words per reply, 48 names,
`ref_wav` still null for every name.

## 3. How the rows were written

Three passes, kept apart in three files so the provenance is visible.

**Pass 1, blind (20 rows).** Written before reading the Gemma set or the frontend. Devices: names that are English words or
non-phonetic romanisations (Prince Mathew, Honey Kapadia, Jolly, Sourav Bhattacharjee, Shaikh Abdul Quddus, Mohd. Rafiq,
S. Stephen Raj, Nikhil P. Nair), Hindi words spelled like English words (the, to, me, us, in, sat, do), Hindi clock fractions
before a digit (`Saade 4 baje`), leading and repeated zeros (`DL 8C AF 0009`, `TN 09 CQ 0007`, `0472`), year-like phone
numbers (`1800-11-1947`), Tamil dotted times with glued case suffixes (`4.45-க்கு`), Indian grouping and decimal lakh / crore,
paise, per-unit prices (`₹50/day`), self-correction, number words next to digits, dose schedules (`1-0-1`), blood pressure
(`140/90`), degrees, URL slashes.

**Pass 2, gap filling (15 rows).** A profile of the 1,218 Gemma rows showed what they lack: no Hindi clock fractions in any
surface, no apostrophe years, no bare-day dates (`8 ko`), no MM/YY expiries, no per-unit prices, no mixed digit + scale-word
amounts, only 6 rows with Hindi "the" and none with "sat" or "char", only 8 English-word names and no initials, 18 of 608
ta-en rows with English words in Tamil script, no ALL-CAPS or all-lowercase SMS. Pass 2 adds all of these, plus niche currency
signs: `₨` (U+20A8) and `௹` (U+0BF9) both meaning Indian rupees, and `$`, `AED`, `฿` at a forex counter.

**Pass 3, attack (15 rows).** Written while running passes 1 and 2 through the local frontend tiers (§5). Each row packs the
devices that were observed to break something.

## 4. What "passes the checker" means, and does not mean

Every row passes `eval_set.validate.check_gold`, the same code gate the Gemma pipeline runs on its own output. That gate
checks form only: fact surfaces copied exactly from the text, every digit or symbol token inside a span, readings with no digits
or symbols, the preferred reading present in the normalised text, script rules per pair. It says nothing about difficulty or about
whether the readings are right. The readings are hand-written; the evidence of difficulty is §5 and §6.

## 5. Attack 1: the no-GPU tiers on this branch (`attack.py`)

Rule chunker (`tagger/rule_chunker.py`), WFST grammars (`normaliser.wfst.api.normalise` on each gold span with its gold tag
and language) and the p3 renderer with no tags (`RegexSystem(tagged=False)`). 50 rows, 206 facts.

| tier | result |
|---|---|
| chunker | 36 facts chunked with the wrong type, 21 split into pieces, 1 missed |
| WFST grammars | 28 top-1 readings not in the accepted set (mostly the deterministic fallback), 1 forbidden, 9 right only within the 5-best |
| regex renderer, no tags | 67 facts not said in any accepted form, 23 said in a forbidden form |

## 6. Attack 2: Member B's frontend on `member_b/eval-v2` (`attack_member_b_renderer.py`)

Worktree of `origin/member_b/eval-v2` at f6ab1bb (the newest commit on the branch at the time of the run). The MuRIL tagger was
replaced by the **gold 14-tag labels**, so the numbers are the ceiling of `frontend_pipeline/adapter.to_render` plus the
`normaliser.p3lib` renderer; a second run used no tags.

| mode | facts | not said in any accepted form | said in a forbidden form | rows fully correct |
|---|---|---|---|---|
| gold tags | 206 | 33 | 4 | 24 of 50 |
| no tags | 206 | 68 | 16 | – |

### Failure catalogue (both attacks)

| failure | examples | which tier |
|---|---|---|
| Hindi fraction word before a digit kept as a Latin word | `Saade 4 baje` -> "Saade चार बजे baje" (clock word doubled), `sawa 3 baje`, `paune 11 baje`, `Saade 3 lakh` | all |
| decimal next to a unit read as a date | `8.4 kg` -> "eighth April kg", `1.1` -> "first January", `98.6°F` -> "one zero zero four F" | regex |
| spaced digit groups read as amounts | `9444 00 1234` -> "nine thousand four hundred forty four", Aadhaar `4521 8890 0034` -> "चार हज़ार पाँच सौ इक्कीस", `1800 425 3800` | regex, chunker |
| decimal crore / lakh | `₹1.5 கோடி` -> "one rupees fifty paise கோடி", `3.25 லட்சம்` -> "three two five" | regex |
| mixed digit + scale-word amounts | `₹2 lakh 50 hazaar`, `2 லட்சம் 35 ஆயிரம் ரூபாய்` | all |
| month-first and lower-case dates | `Nov 7` -> "Nov seven o'clock", `டிசம்பர் 2` -> "டிசம்பர் two", `15 nov`, `Dec '26` | all |
| apostrophe years, ISO dates, FY ranges | `12 Nov '26` split at the apostrophe, `2026-11-04` digit by digit, `'25-'26` -> "twenty five dash twenty six" | all |
| military time, dotted dates | `2130 hrs`, `12.11`, `15.11`, `8.11.2026` | eval-v2, WFST |
| Tamil glued ordinal suffix | `30-ஆம்` -> "thirty ஆம்" / "முப்பதுஆம்", `1ஆம் தேதி ஜனவரி 2027`, `ஜனவரி 5-ஆம் தேதி` -> "ஐந்து தேதி" | all |
| dashed ranges read as dates | `2-3 நாள்ல` -> "second March நாள்ல" | regex |
| symbols glued to money | `~₹1,416` -> "one four one six", `₹2L+` -> "two L plus", `₹5,000` after `~` -> "five zero zero zero" | regex, eval-v2 |
| non-₹ currency marks | `₨1,000`, `௹300`, `฿2,000` lose the currency; `AED 500` -> "five hundred rupees" | all |
| per-unit prices with a slash | `₹4.50/sq.ft` -> "four fifty S Q F T", `ரூ.78,900` keeps "ரூ." | eval-v2 |
| abbreviations spelled or left | `a/c` -> "A slash C", `p.a.` -> "P dot A", `Ref no.` -> "Ref no", `Re. 1` -> "Re dot one", `w.e.f.` | WFST, regex |
| codes | `*123#` -> "one two three", `14/7` -> "two", `upi/529835410221`, `cybercrime.gov.in`, `Nov 2/0417` | eval-v2, regex |
| plates with a digit-letter mix | `DL 8C AF 0009` leaves DL / AF as words | regex |
| emails | handle spelled letter by letter ("O K A X I S"); allowed by Appendix B, so these readings should be added to the gold | eval-v2, WFST |

The 24 rows the eval-v2 renderer gets fully right are those whose difficulty sits in the words around the facts (homographs,
English-word names, counts in words, brand versus surname). A span renderer never sees those; they are aimed at the tagger
and the TTS.

## 7. How hard is this for a very good normaliser?

Honest split. About 20 rows are mostly **format** traps (leading zeros, apostrophe years, ISO dates, glued suffixes, ₨ / ௹,
`~`, `+`): a normaliser with wide coverage handles them, and they earn their place only because every tier here fails them
today. About 30 rows need **context**, not coverage, and should hurt any span-by-span system: `sat ko nahi, 8 ko` (seven in
words, a date in digits), `do 2000 ke note`, `Saade 3 lakh` and `paune 5 baje` (the digit is not the value), `Nov 7, 7 PM`,
`kal 3 se 5 ke beech` (bare hours), `11/26` as an expiry beside `12/11` as a date, `2L` litre versus lakh, `1930` and `1947`
as helplines, `Tata` as a surname then a brand, `Prince` / `Honey` / `Sunny` / `Lovely` / `Daisy` / `Jolly` as names, `the` /
`to` / `me` / `us` / `in` as Hindi, `A/C` account, `140/90` blood pressure, `14/7` door number, `Re. 1`.

## 8. Per-row results

Counts of official facts a tier got wrong (chunker: wrong type, split or missed; WFST: top-1 not accepted or forbidden; regex
and eval-v2: not said in an accepted form or said in a forbidden form).

| id | text | facts | chunker | WFST | regex (no tags) | eval-v2 renderer (gold tags) |
|---|---|---|---|---|---|---|
| hi-en:01 | Prince Mathew ji, aap jo 2 form bhar ke gaye the, woh 3 din me process ho gaye hain. Saade 4 baje tak ₹1,20,000 aapke a/c me aa jayenge. | 2 | 0 | 1 | 1 | 1 |
| hi-en:02 | Teena ji, sat ko nahi, 8 ko aana hai; do baje wale slot me Dr. Kiran Bisht milengi. Fee ₹500 cash ya UPI kiran.bisht@okaxis pe. | 3 | 1 | 1 | 1 | 1 |
| hi-en:03 | Jo log 10AM se pehle line me the, us list me aapka token A-204 hai. In sab ko 1:15PM tak call aa jayega, to intezaar karein. | 3 | 0 | 0 | 1 | 0 |
| hi-en:04 | Sourav Bhattacharjee ji, aapka home loan ₹32.5 lakh 8.35% p.a. pe approve hua hai; EMI ₹28,640 har mahine ki 7 se 12 tareekh ke beech katega, 240 mahine tak. | 4 | 2 | 1 | 0 | 0 |
| hi-en:05 | Gaadi DL 8C AF 0009 ka challan ₹2,000 pending hai. Helpline 1800-11-1947 ya WhatsApp 98100 00123 par likhein; 7 din me pay nahi hua to court me jayega. | 4 | 1 | 0 | 1 | 0 |
| hi-en:06 | Jolly ji, aapka BP 140/90 aur sugar 182 mg/dL aaya hai. Tab Metformin 500 mg 1-0-1 khane ke baad, 15 din baad 11:30 pe review, fever 101°F se upar ho to turant aayein. | 1 | 0 | 0 | 0 | 0 |
| hi-en:07 | Shaikh Abdul Quddus sahab, aapka Aadhaar 4521 8890 0034 se linked ration card 02-02-2026 ko renew hoga; FY 2025-26 ki subsidy ₹1,086.50 PIN 110006 wale address pe DBT se aayegi. | 5 | 1 | 1 | 2 | 0 |
| hi-en:08 | Ms. Honey Kapadia, flight 6E-2134 DEL-BLR 12 Nov '26 ko 06:20 hrs par hai; Terminal 1D, gate 24B, seat 14F. Web check-in 48 hrs pehle khulega, 15 kg baggage free. | 3 | 1 | 1 | 0 | 0 |
| hi-en:09 | Sorry, galti ho gayi, amount ₹45,000 nahi, ₹54,000 hai. Aapne 2000 ke jo do note aur 500 ke paanch note jama kiye the, unka total ₹6,500 hi banta hai. Ref no. CDM/2026/0411. | 4 | 1 | 0 | 0 | 0 |
| hi-en:10 | Nikhil P. Nair ji, ₹1.2L ka personal loan 12 months ke liye approx ₹10.7k/month EMI pe milega; processing fee 1% + GST, total ~₹1,416. Interested ho to 1 press karein. | 3 | 0 | 0 | 1 | 1 |
| ta-en:01 | திரு. S. Stephen Raj-க்கு வணக்கம், உங்க appointment Dr. Mercy Wilson-ஓட நாளைக்கு மாலை 4.45-க்கு confirm ஆகிடுச்சு. Consultation fee ₹650, room no. 3B, 2வது floor. | 2 | 1 | 1 | 1 | 1 |
| ta-en:02 | உங்க SB account-ல 15.11.2026 அன்று ₹2,48,500 NEFT மூலமா வந்திருக்கு, IFSC IOBA0001234, sender UPI id meena.k@okicici-ல இருந்து. Balance இப்போ 3.25 லட்சம் ரூபாய். | 5 | 0 | 1 | 1 | 1 |
| ta-en:03 | உங்க vehicle TN 09 CQ 0007-க்கு fitness certificate நவம்பர் 30-ஆம் தேதி expire ஆகுது. RTO Chennai South-ல காலை 10 மணி முதல் மதியம் 1 மணி வரை renewal; fee ₹1,000, late fine ₹50/day. | 6 | 2 | 1 | 2 | 0 |
| ta-en:04 | Baby Shalini-க்கு Dr. Jerome Sebastian prescribe பண்ண syrup Calpol 250mg/5ml, 5ml x 3 ஒரு நாளைக்கு, 3 நாள். Weight 8.4 kg, temperature 100.4°F. Next visit 12/11 காலை 9.30. | 2 | 1 | 0 | 1 | 0 |
| ta-en:05 | PNR 8402176593, train 12685 Chennai–Mangaluru Express, Nov 14 இரவு 22:40-க்கு Egmore-ல இருந்து. Coach S7, berth 23 lower, platform 4. ஒரு ஆளுக்கு fare ₹1,235. | 5 | 0 | 1 | 1 | 1 |
| ta-en:06 | Mohd. Rafiq அவர்களே, உங்க property-க்கு ₹1.5 கோடி valuation வந்திருக்கு; loan 75% LTV-ல ₹1,12,50,000 வரை கிடைக்கும், 9.1% interest. Branch visit Friday 11 மணிக்கு, 2 witness-ஓட வாங்க. | 3 | 1 | 1 | 1 | 1 |
| ta-en:07 | உங்க OTP 0472 ஆகும்; 10 நிமிஷத்துக்குள்ள enter பண்ணுங்க, யாருக்கும் share பண்ணாதீங்க. Help-க்கு 1800 425 3800-ஐ கூப்பிடுங்க, இல்லன்னா 99400 11122-க்கு missed call குடுங்க. | 3 | 0 | 0 | 1 | 0 |
| ta-en:08 | Kavitha madam, உங்க order #TN-88213 (iPhone 15 128GB) 2-3 நாள்ல deliver ஆகும், Nov 7, 7 PM-க்கு முன்னாடி. EMI ₹2,999 x 12 months, no cost. Tracking link dlvr.in/k7Qz9. | 5 | 0 | 1 | 1 | 2 |
| ta-en:09 | Policy LIC-TN/5543/2019-ன் premium ₹14,760 due date 31/03/2027. Sum assured 10 லட்சம், nominee திருமதி Rose Mary Antony, DOB 05-08-1962. Status-க்கு 9444 00 1234-க்கு SMS பண்ணுங்க. | 6 | 1 | 0 | 2 | 0 |
| ta-en:10 | EB consumer no. 04-521-889-0012-ன் bill period 16/09 முதல் 15/11 வரை, units 412 kWh, amount ரூ.1,248.60. Due date டிசம்பர் 2; அதுக்கு அப்புறம் 1.5% late fee. | 5 | 1 | 0 | 2 | 0 |
| hi-en:11 | AAPKA PAN ABCPE1234F AADHAAR SE LINK NAHI HAI. 30 JUNE TAK LINK KARO NAHI TO ₨1,000 FINE LAGEGI. HELP 1800 180 1961. - INCOME TAX DEPT | 4 | 1 | 0 | 1 | 1 |
| hi-en:12 | aapke sbi a/c xx4521 se rs 2499 debit hua h 04-11-26 ko 09:12 pe, ref upi/529835410221. agar aapne nahi kiya to turant 1930 pe call karein ya sms BLOCK to 567676 | 7 | 1 | 0 | 1 | 1 |
| hi-en:13 | Card ending 7731 (expiry 11/26) pe ₹0.00 ka verification hold 2026-11-04 ko laga tha; actual charge ₹1,299 Monday, 10 Nov ko lagega. OTP ya CVV kisi ko na batayein, Mrs. Lovely Arora. | 6 | 1 | 0 | 3 | 0 |
| hi-en:14 | Dedh baje wala slot bhar gaya, Charu ji; ab sawa 3 baje ya paune 5 baje me se chun lein. Dr. Vyas 4th floor, room 7 me baithte hain, fee ₹700 counter pe. | 3 | 0 | 2 | 2 | 2 |
| hi-en:15 | Satnam Gill ji, claim ₹2 lakh 50 hazaar approve hua hai; usme se 1.5 lakh rupaye 48 ghante me aur baaki 15-20 din me aayenge. Hospital bill ka 10% TDS kat sakta hai. Ref HLT/00912. | 3 | 1 | 1 | 1 | 1 |
| hi-en:16 | Mrs. Daisy D'Souza, aapke forex card pe $1,200 aur AED 500 load ho gaya, total ₹1,13,420 (rate 84.05 aur 22.90); ฿2,000 abhi pending hai. Card 4532 XXXX XXXX 0098, valid thru 09/29. | 6 | 4 | 2 | 4 | 2 |
| hi-en:17 | Section 80C me ₹1.5 lakh tak deduction milta hai. AY 2026-27 ki ITR 31st July tak bharein; late file karne pe u/s 234F ₹5,000 fee (income > ₹5L) ya ₹1,000 lagti hai. | 6 | 1 | 1 | 1 | 0 |
| hi-en:18 | Mr. Sunny Tata se baat karein, Tata Motors Pune office, 020-6601 7788 ext. 204; Sunny ji kal 3 se 5 ke beech free hain, 2 ghante ka slot rakha hai, Thursday 6 Nov. | 4 | 3 | 0 | 1 | 0 |
| ta-en:11 | உங்க டிக்கெட் கன்ஃபர்ம் ஆயிடுச்சு. பஸ் நம்பர் TN 01 AN 2040, சீட் 23-24, பிக்கப் பாயின்ட் கோயம்பேடு 10.15 PM. டிரைவர் ரவி, 98412 34567. ஹேப்பி ஜர்னி! | 3 | 0 | 0 | 1 | 0 |
| ta-en:12 | pnr 4521873690 confirm. train 12671 nilgiri exp 15 nov 11.55pmக்கு mas-ல இருந்து கிளம்பும். coach s4 berth 17. fare rs 455 x 2 = rs 910. சரியா? | 6 | 1 | 0 | 3 | 1 |
| ta-en:13 | உங்க FD maturity amount 2 லட்சம் 35 ஆயிரம் ரூபாய்; அதுல TDS 10% பிடித்தம் ஆகும். ரெண்டு 2000 ரூபாய் நோட்டா வேணும்னா branch-ல முன்னாடியே சொல்லுங்க. Maturity date 1ஆம் தேதி ஜனவரி 2027. | 3 | 2 | 2 | 3 | 2 |
| ta-en:14 | ஜான் பீட்டர் சார், உங்க appointment Dr. Fathima Rizwana-கிட்ட பி.ப 3.30-க்கு. Token 14, OP fee ௹300, senior citizen 20% off போட்டா ₹240. Hospital landline 0422-234 5678. | 4 | 3 | 1 | 3 | 0 |
| ta-en:15 | Bus TNSTC-0458 Chennai → Madurai 2026-11-08 2130 hrs-க்கு கிளம்பும், journey 7:45 hrs, 462 km. Seat 2B window side. Fare ₹689 incl. GST, cancellation 1 மணி நேரம் முன்னாடி வரை free. | 4 | 0 | 0 | 1 | 2 |
| ta-en:16 | உங்க ration card-ல 4 பேர் இருக்காங்க; நவம்பர் மாசம் 20 கிலோ அரிசி free, 2 கிலோ சர்க்கரை ₹25/kg-ல கிடைக்கும். Smart card no. 33 1234 5678 90. PDS shop 1042-ல காலை 9 - மதியம் 1 வரை திறந்திருக்கும். | 4 | 3 | 1 | 1 | 1 |
| ta-en:17 | Mr. Jose Kutty (DOB 12-03-1958) report ready. Hb 11.2 g/dL, HbA1c 7.8%, Vitamin D 18 ng/mL, creatinine 1.1. Report ID LAB-2026-11-00417; Dr. Sheela Varghese-ஐ 2 வாரத்துல பாருங்க. | 2 | 0 | 0 | 0 | 0 |
| hi-en:19 | Saade 3 lakh ka top-up loan dhai saal ke liye approve hai; pehli EMI ₹14,850 paune 11 baje tak account se katega. Confirm karne ke liye 1 dabayein, Mr. Bunty Lamba. | 3 | 0 | 2 | 2 | 2 |
| hi-en:20 | Baby ka weight 3.8 kg se 4.2 kg ho gaya, height 54.5 cm; temperature 98.6°F normal hai. Vaccine 12.11 ko subah 9.15 par, Dr. Rosy Fernandes ke paas, fee ₹350. | 3 | 2 | 1 | 1 | 1 |
| hi-en:21 | Aapka account 3344 5566 7788 Aadhaar 9876 5432 1098 se seed ho gaya. Shikayat ke liye 1800 11 4000 ya 155 260 par call karein, ya 9220 0000 22 pe WhatsApp. | 5 | 1 | 0 | 5 | 0 |
| hi-en:22 | Diwali offer, ₹2L+ ke purchase pe ~₹5,000 cashback, <24 hrs me credit; FY '25-'26 ki statement 15 Nov '26 tak aa jayegi. Interest 7.1% p.a. hi rahega, Ms. Pinky Jindal. | 4 | 2 | 3 | 3 | 2 |
| hi-en:23 | Complaint 2026-11-02 ko register hui, token Nov 2/0417. Resolution 10 working days me, yaani Nov 16 tak. Fraud ho to 1930 pe ya cybercrime.gov.in pe report karein, Ravi Shankar ji. | 5 | 3 | 0 | 5 | 2 |
| hi-en:24 | Gaadi KA 05 MJ 2026 ka insurance w.e.f. 01/12/2026 renew hoga, premium Rs. 8,450/- (incl. GST), IDV approx. 4.2L. Ph: 080-2345 6789, a/c no. 0012 3456 7890 se autopay. | 6 | 1 | 0 | 5 | 0 |
| hi-en:25 | Delivery 2-3 din me, 4-5 baar try karenge; slot 10AM-1PM ya 6-9 PM chunein. Order #OD-2026-11-00981, COD ₹1,049; 10-12 log pehle se queue me hain, Ms. Dolly Sequeira. | 2 | 0 | 0 | 0 | 0 |
| ta-en:18 | உங்க flat-க்கு ₹1.25 கோடி quote வந்திருக்கு; registration 7.5 லட்சம், maintenance ₹4.50/sq.ft. Loan 85% வரை, EMI ரூ.78,900. Agent Joseph Prabhakar-ஐ 98840 00123-ல கூப்பிடுங்க. | 5 | 0 | 2 | 4 | 2 |
| ta-en:19 | ஜனவரி 5-ஆம் தேதி முதல் 3வது floor OPD மூடியிருக்கும்; Dr. Benjamin Franklin-ஓட consultation பிப்ரவரி 2 முதல் 1ஆம் மாடி, room 12-ல. Appointment 044-2829 1000-ல, fee ₹400 முதல். | 4 | 1 | 1 | 3 | 0 |
| ta-en:20 | Gas booking-க்கு 1800 233 3555 கூப்பிடுங்க, இல்ல 7718 955 555-க்கு missed call. Consumer no. 60 1234 5678, next refill 21 நாள் கழிச்சு, subsidy ₹37.50 account-ல வரும். | 4 | 1 | 0 | 3 | 0 |
| ta-en:21 | Patient Anto Jeyakumar, BP 130/85, sugar 6.8 mmol/L, weight 71.2 kg, SpO2 97%. Discharge 8.11.2026 காலை 10.30; follow-up 15.11 அன்று Dr. Pushpa Lazarus-ஓட, fee ₹350. | 4 | 2 | 1 | 1 | 1 |
| ta-en:22 | Recharge plan ரூ.239/- 28 நாள் validity, 1.5GB/day; Re. 1 processing fee, cashback Rs 25.50 48 மணி நேரத்தில். Balance check *123#, customer care 198-க்கு free call. Thanks, Maria Selvi! | 5 | 3 | 2 | 5 | 1 |
| ta-en:23 | FY '24-'25 ITR refund ₹18,640 Dec '26-ல வரும். உங்க car TN 22 BZ 1999 road tax 2027 வரை paid. Address PIN 600 028, landmark Ambedkar statue, 2nd Street, Door No. 14/7. | 7 | 4 | 3 | 5 | 2 |
| ta-en:24 | Victor Immanuel அண்ணா, உங்க Swiggy order ஆறு items, 2 பிரியாணி + 1 ரெண்டு-litre Pepsi, total ரூ 648. Rider Daniel 15 நிமிஷத்துல வருவார், OTP 2 1 7 9 சொல்லுங்க. Rate பண்ணுங்க, 5 star! | 2 | 1 | 0 | 1 | 0 |
| ta-en:25 | Mrs. Jenifer Anto, PNR 2N7K9Q flight 6E 433 MAA-COK 09 Dec '26 06:05-க்கு; bag 15kg+7kg, seat 21C. Fare ₹4,899 + ₹350 convenience fee, UPI jenifer.a@okhdfcbank-ல paid. Boarding 05:20, gate 7. | 8 | 2 | 2 | 1 | 2 |

## 9. Open decisions

- `ta-en:11` writes English words in Tamil script (டிக்கெட், பஸ்). A real SMS convention, but the PS asks for English in Latin
  script. Keep or drop.
- Single-digit surfaces (`8 ko`, `3 se 5`, `காலை 9`) are unambiguous for listeners but awkward in the answers file.
- Email handles spelled letter by letter are allowed by Appendix B; add those readings to the gold or keep the gold as the
  natural "word" readings only.
- The name recordings (`ref_wav`) with Appendix D consent still have to be made for 48 names.

## 10. Next

1. Replace the ~20 format-only rows with discourse-dependent ones: the same string twice with two meanings in one reply (`10/11`
   as marks then as a date, `2 L paani` then `₹2L`, `7 ko` then `7 baje`), a bare number whose type is fixed only by the previous
   sentence, Hindi number words at clause boundaries (`... pe char. Baje ...`), names that are month or place words.
2. Run the MuRIL V2 tagger on the cluster over the 50 texts so the eval-v2 numbers reflect the real pipeline rather than gold tags.
3. Fix the recurring causes where they belong: `normaliser/wfst` (clock.py and money.py prefix words, dates.py apostrophe and
   month-first forms, codes.py spaced groups), `tagger/rule_chunker.py`, and the adapter's handling of `Saade … baje`.

## Follow-up: fixes (2026-11-05, Member B + Claude)

Fixed in `normaliser/p3lib/layers/layer7_redteam.py` and `frontend_pipeline/adapter.py` (PR `member_b/renderer-redteam`). Only
readings that are certain were added; a span no rule reads still goes to the digit fallback and the escalation report.

- Adapter: a tagged span is read left to right as the longest run some parser accepts, then the rest ("Nov 7, 7 PM" is a
  date and a time; "Saade 4 baje" one time); a bare number in a DATETIME span with no time word is a day or a year, never
  a clock time ("20 tareekh"); percent tagged MONEY keeps its point; `user@handle` is a UPI ID; "14/7" and "140/90" are
  "by"; a Tamil case ending glued to a Latin token is its own word (`yblக்கு`).
- Renderer: Hindi fraction words (saade / sawa / paune / dedh / dhai, Latin and Devanagari) in times and amounts; Tamil
  ordinal dates ("8ஆம் தேதி", "ஜனவரி 5-ஆம் தேதி"); "Dec '26"; bare years (Hindi 1947 = उन्नीस सौ सैंतालीस) and fiscal
  years ("FY 2024-25"); amounts with "~", a leading minus, a trailing "+", "US$", ₨, "3Crs", "780.000.000 TL",
  compound amounts ("4 lakh 50 thousand", "77 हजार करोड़"), "/sq.ft", 20 more currencies, USSD codes ("*123#");
  Hindi 24-hour times carry the period word (22:15 = रात सवा दस बजे); Tamil per-unit amounts in spoken order
  (ஒரு கிலோ இருபத்தைந்து ரூபாய்); "one rupee" / "one dollar" singular; நிமிடம்+க்கு = நிமிடத்துக்கு; UPI handles and
  e-mail domains say known words and spell acronyms ("rahul dot k at ok axis", "help at ninety nine acres dot com");
  फरवरी and மூவாயிரம் spellings. Untagged mode: "Rs 500", "₹ 3,450", "$120", "4pm", "3rd", "18,500", "2.5 kg",
  "3-5 din", "2026-12-31", "Nov 15", "10:00 बजे", units after a number.
- Not changed (not certain, or a convention to settle with the eval set): Tamil number sandhi (gold writes
  "இருபத்தி நான்கு", the renderer "இருபத்துநான்கு"; both are correct and this is the largest remaining Tamil loss),
  Tamil odd-minute times ("H M மணி" vs "H மணி M நிமிடம்"), "8 baje" without a period word, "Nk" outside a MONEY tag
  (4K camera vs ₹4k), "12.11" as a date, "1/2" as a fraction in untagged text.

Gold tags, same harness as above (`attack_member_b_renderer.py` / the eval_set text scorer):

| set | before | after |
|---|---|---|
| handwritten 50 rows, facts right | 168 / 206 (33 not said, 5 forbidden) | 196 / 206 (9 not said, 1 forbidden) |
| handwritten, other spans right | 163 / 215 | 168 / 215 |
| holy validation, facts right | 1384 / 1688 (hi-en 90.6%, ta-en 72.2%) | 1449 / 1688 (hi-en 93.9%, ta-en 76.8%) |
| holy validation, facts with a forbidden reading | 18 | 7 |
| holy validation, other spans right | 567 / 942 | 583 / 942 |

The blank-slate model red-team (494 untagged and gold-tagged cases) renders with no crash and no digit left in any
output after the fixes.

### Round 2 (same day): 858 realistic agent replies, blank-slate model red-team, three modes each

Wrong values found and fixed (gold-tag mode, so renderer bugs): "50 paise" / "75 पैसे" / "50 பைசா" read as rupees;
unit letters on quantities read as money ("250L" lakh rupees, "5M users" million rupees, "2.5k followers" rupees,
"30m" million); a leading minus dropped together with the decimal point ("-2.3%" = "two three percent", "₹-500",
"-5°C"); decimals before a glued unit dropped ("101.5°F" = "one hundred one five", "1.5GB/day", "4.5/5");
"20-25°C" losing its "to"; "₹12 LPA" = "twelve rupees"; "1990s" spelled; "245/2025" (FIR) read as "by"; a time word
or தேதி just outside the tagged span said twice ("रात नौ बजे baje", "மணி மணி", "தேதி தேதி"); romanised suffixes and
Hindi postpositions glued to phone numbers spelled as letters ("-ku" = "K U"); Tamil case endings after a year
deleted ("2019-ல்") or glued wrongly (now பத்தொன்பதில்); "மணிக்கு" swallowed when a Tamil time is read in English;
"xxxx5678" masks left as a word; "p.a." / "e.g." dots turned into a sentence break. Quantities tagged CARDINAL /
MEASURE are now never read as rupees unless a currency marker is present. All 1,352 red-team cases (both rounds)
render with no crash and no digit left; `frontend_pipeline/tests`: 105 passed. Gold-tag numbers unchanged within
noise (handwritten others 168 -> 172 / 215).
