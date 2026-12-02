# Tagger problems to fix (29 Nov 2026)

This report lists the errors of the final tagger that still cost facts end to end, with examples, so they can be fixed in
the training data or in the model. The tagger is `final_v7` run B, seed 4, step 30,000 (`B_s4`), the runtime tagger since
29 Nov (`docs/components/tagger.md`). The earlier dossier (`docs/archive/reports/tagger_failure_dossier.md`, 19 Nov) measured the V2 tagger
with the regex renderer; both have since been replaced.

## How it was measured

- **Reader:** the final system's reader, the P1 planner in front of the span renderer, as of commit `a057e374` (29 Nov).
- **Sets:**
  - validation (`eval/data/clean`): 1,187 replies, 1,994 facts;
  - dev-R (`eval/data/devr`, tune + hold): 1,312 replies, 2,148 facts.

  The test split was not read.
- **Tagger output:** the labels, attributes and attribute probabilities the final tagger wrote on the cluster, with the
  same runs' transliterations. These come from its validation report and from the checkpoint pick on dev-R.
- **Lost to the tagger:** a fact is lost when it is right with the gold tags (`spans@decode`) and wrong with the tagger's
  tags (`spans@e2e`). The verdict is the strict text verdict of `eval/runner/score.py` (`Judge.strict`); there is no audio.
- **Two references:** each lost fact is compared with
  - the eval's fact spans (what is scored), and
  - the v7 relabel of the same sentence (`eval/data/labels_v7/`). These are the conventions of
    `docs/components/tags_v7.md`, which the tagger was trained on.

  Where the tagger agrees with v7, the fault lies in a convention or the renderer, not in the tagger.

```
python -m eval.experiments.questionnaire.hi_ta_decode --split validation --out decode.jsonl
python -m eval.experiments.questionnaire.hi_ta_decode --split validation --labels LABELS --xlit XLIT --out e2e.jsonl
python -m eval.experiments.questionnaire.tagger_misses --decode decode.jsonl --e2e e2e.jsonl --labels LABELS \
    --v7 eval/data/labels_v7/val.jsonl --out misses.jsonl
# dev-R: add --set devr --split all to all three commands, and use --v7 eval/data/labels_v7/devr.jsonl
```

The labels and outputs used here are in `outputs/questionnaire/tagger_problems/`, which is not in git.

## 1. Summary

| Set | Pair | Facts | Gold tags | Tagger's tags | Lost to the tagger | Right only with the tagger's |
|---|---|---|---|---|---|---|
| validation | hi-en | 1,066 | 97.9% | 97.6% | 6 | 2 |
| validation | ta-en | 928 | 95.8% | 94.4% | 17 | 4 |
| dev-R | hi-en | 1,020 | 97.1% | 95.6% | 21 | 6 |
| dev-R | ta-en | 1,128 | 90.5% | 90.0% | 21 | 15 |

- **65 facts are lost:** 23 on validation and 42 on dev-R.
- **63 of the 65 break the tagger's own v7 labels as well.** These are model errors under the conventions it was
  trained on, so training data can fix them. The other two:
  - `45.000.000 TL`: the tagger follows v7, and the eval disagrees with itself (§4).
  - `8-ம் தேதி March`: v7 also leaves `March` out of the date.
- **8 of the 65 are natural readings** that the strict check or the gold does not accept. They are marked "natural" in
  the tables; §4 lists the ones that need a gold, scorer or label fix. The other 57 are wrong in the audio: a date read
  as a fraction, a clock time as a count of hours, an amount without its currency, or digits left unread.
- **The previous tagger lost more.** `m_ind v6_ind` (the 28 Nov bench run) lost 39 validation facts; B_s4 loses 23
  (§5).

## 2. The problems, by facts lost

| # | Problem | Lost (val + dev-R) | Spans of this shape tagged as v7 (val; dev-R) |
|---|---|---|---|
| 1 | A compact date or time read as another kind of number | 13 (0 + 13) | `d/m` dates 18 of 19; 63 of 71 |
| 2 | A word of a date or time left out of the span | 11 (6 + 5) | Tamil month + day 0 of 10; date + Tamil date noun 4 of 15; 17 of 61 |
| 3 | A span joins two facts, or runs on into the next word | 9 (5 + 4) | — |
| 4 | Years, numbers and codes confused | 8 (3 + 5) | bare years 14 of 16; 81 of 88 |
| 5 | A 24-hour clock time with `hrs` tagged MEASURE | 7 (3 + 4) | 4 of 7; 7 of 12 |
| 6 | An amount glued to a symbol or a short form not tagged MONEY | 7 (1 + 6) | — |
| 7 | A currency code split from its amount | 5 (2 + 3) | 4 of 7; 19 of 22 |
| 8 | The reading language of a number span | 5 (3 + 2) | the rules do not fix it (§2.8) |

In the tables below, "Written" shows the span with its neighbours, "Tagger" the tagger's span and class, "Said" what the
reply said, and "Expected" the gold reading.

### 2.1 Compact dates and times read as other numbers (13, all on dev-R)

| Written | Tagger | Said | Expected |
|---|---|---|---|
| `DELIVERY 4/5 KO HOGI` | `4/5` SCORE (out of) | four out of five | चार मई |
| `AGAR 2/5 TAK PAYMENT` | `2/5` FRACTION | दो बटा पाँच | दो मई |
| `3/4 KI LAST` | `3/4` FRACTION | तीन चौथाई | तीन अप्रैल |
| `mandi-க்கு 1/8 அன்னைக்கு வாங்க` | `1/8` FRACTION | எட்டில் ஒன்று | ஆகஸ்ட் ஒன்றாம் தேதி |
| `solution-ஐ 4/10 குள்ள update` | `4/10` SCORE (out of) | பத்துக்கு நான்கு | அக்டோபர் நான்காம் தேதி |
| `tuition fees 8th tak jama` | `8th` ORDINAL | आठवां | आठ तारीख |
| `order Dt. 08SEP26 ke hisaab` | `08SEP26` ID | zero eight S E P two six | आठ सितंबर दो हज़ार छब्बीस |
| `pin code-க்கு 21AUG25 delivery` | `21AUG25` ID | two one A U G two five | ஆகஸ்ட் இருபத்தியொன்றாம் தேதி … |
| `DEPARTURE TIME 8.45 HAI` | `8.45` CARDINAL | eight point four five | पौने नौ बजे |
| `verify பண்ண 4.40 slot-ல call` | `4.40` CARDINAL | நான்கு புள்ளி நான்கு | நாலு நாற்பது |

There are 8 `d/m` dates, one day of the month as an ordinal, two compact `DDMONYY` dates and two `H.MM` clock times.
- **The cue is next to the number:** a date cue right after it (`KO`, `TAK`, `SE`, `KI`, `அன்னைக்கு`, `குள்ள`,
  `DATE-க்கு`), or a time word before it (`DEPARTURE TIME`, `slot`).
- **v7 makes them DATETIME** (B1, B2).
- **Five of the eight `d/m` misses are written in capitals.**
- **Existing cells are too narrow.** The generation cells `pair.date_vs_fraction`, `pair.marks_vs_date` and
  `pair.day_vs_ordinal` (`dataset_generation/data/final_v7/cells.py`) train the contrast, but only with `tak` / `வரை` /
  `ko` / `அன்று`, in lower case, and `marks_vs_date` only with `/10`.

**Fix:** widen those cells:
- more cues: `ko`, `se`, `ki`, `tak`, also in capitals; `அன்னைக்கு`, `குள்ள`, `-க்குள்ள`, `DATE-க்கு`;
- both parts at most 12 (`4/5`, `3/4`, `1/8`);
- `DDMONYY` dates as DATETIME;
- `H.MM` after a time word as a clock time.

### 2.2 A word of a date or time left out of the span (11)

| Written | Tagger span | Said | Expected |
|---|---|---|---|
| `kyunki January 28, 2025 ko` | `28, 2025` | जेनुअरी अट्ठाईस दो हज़ार पच्चीस | अट्ठाईस जनवरी दो हज़ार पच्चीस |
| `Siddiqui ki Nov 3 wali report` | `3` | नोव तीन तारीख | तीन नवंबर |
| `Apr 19 ki admission` | `19` | एपीआर उन्नीस तारीख | उन्नीस अप्रैल |
| `Nov 9 அன்னைக்கு delivery` | `9` | Nov ஒன்பதாம் தேதி | நவம்பர் ஒன்பதாம் தேதி |
| `சடலம் இன்று காலை மணி 9.` | `9.` | காலை மணி ஒன்பதாம் தேதி | காலை ஒன்பது மணி |
| `payment 16th Aug '27 date-க்குள்ள` | `16th Aug` | ஆகஸ்ட் பதினாறு twenty seven | ஆகஸ்ட் பதினாறு இருபத்தேழு |
| `சரிபார்த்து 17OCT26 தேதிக்குள்ள` | `17OCT26` | அக்டோபர் பதினேழு இரண்டாயிரத்து இருபத்தாறு தேதிக்குள்ள | அக்டோபர் பதினேழாம் தேதி இரண்டாயிரத்து இருபத்தாறு |
| `அன்று மு.ப 10.30-க்கு office-க்கு` | `10.30-க்கு` | முற்பகல் பத்தரை மணிக்கு (natural) | காலை பத்து முப்பது |
| `நிலையில் ஜூன் 13 அன்று` | `13` | ஜூன் பதின்மூன்றாம் தேதி (natural) | ஜூன் பதிமூன்றாம் தேதி |

Most of the misses in this group cost nothing, so it is larger than its lost facts. Against v7, across all spans:
- **A Tamil-script month before the day is never inside the span:** 0 of 10 on validation (`ஆகஸ்ட் 31`, `மார்ச் 11`, `ஜூன் 13` ...).
- **A closing Tamil date noun is inside in only 21 of 76** (`17-09-25 தேதிக்குள்ள`, `Jul 4 தேதிக்குள்ள`).
- **An English month is left out 10 times** (`October 31 tak`, `Feb 6 KO`, `April 28, 2025 அன்று`).

What a miss sounds like depends on the word:
- **Harmless:**
  - A Tamil month left out is still said as written, before the day.
  - A date noun left out is read by the date reader through its context.
- **Audible:**
  - an English abbreviation said as a word or letters (`नोव`, `एपीआर`, `Nov`);
  - a clock word read as a date (`காலை மணி 9`);
  - a two-digit year read in English.

**Fix:** training rows with:
- the month before the day (Tamil script, and English abbreviations in Hinglish, in capitals too);
- closing date nouns with case endings inside the date (convention B8);
- `காலை மணி N` and the Tamil period abbreviations `மு.ப` / `பி.ப` inside the time;
- `'27` after a month inside the date.

### 2.3 A span joins two facts or runs on (9)

| Written | Tagger span | Said | Expected |
|---|---|---|---|
| `4 x ₹2,000 notes ka` (hi; the same in ta) | `4 x ₹2,000` SCORE | 4 X ₹ 2,000 | दो हज़ार रुपये (`4` CARDINAL, `x` plain, `₹2,000` MONEY) |
| `2 x ₹500 notes-ஓட` | `2 x ₹500` CARDINAL | 2 X ₹ 500 | ஐநூறு ரூபாய் |
| `(YoY) ரூ.27,067 கோடியிலிருந்து 15% அதிகரித்து` | one RANGE | ரூ 27,067 கோடியிலிருந்து 15 % | இருபத்தேழாயிரத்து அறுபத்தேழு கோடி ரூபாயிலிருந்து |
| `area-ல 05/11 10am முதல் 16:30 வரை` | one RANGE | 0 5 11 10 A M முதல் 16 30 | நவம்பர் ஐந்தாம் தேதி (then the time range) |
| `பண்ணுங்க. 1 Sep முதல் 6-7 தேதி` | one RANGE | 1 Sep முதல் 6 7 தேதி | செப்டம்பர் ஒன்றாம் தேதி … |
| `total payment 8 lakh... 8.5 lakh pending` | one MONEY | आठ lakh साढ़े आठ lakh | साढ़े आठ लाख रुपये |
| `loan 1L-ல இருந்து Rs` | `1L-ல இருந்து` MONEY | 1 L ல இருந்து | ஒரு லட்சம் |
| `cancel ஆயிடுச்சு. ₹100 min order` | `₹100 min` MEASURE | ₹ 100 | நூறு ரூபாய் (`min` = minimum, SHORT) |

**Why it costs:** a span that holds two facts has no grammar parse, so the baseline reads it and leaves digits or
symbols. Some of this comes from the training cells themselves:
- **`N x ₹amount`:** the `SCORE.by` cell teaches `2x3` as one span. `4 x ₹2,000` needs the contrast the v7 gold
  already has: CARDINAL, plain `x`, MONEY.
- **`₹100 min order`:** the `pair.min` cell has `min N` (SHORT) and `N min` (MEASURE), so `₹100 min order` looks
  like minutes.
- **A date before a range:** B26 (two facts are two spans) fixed date + time in this tagger, but a date followed by a
  range is still merged.

**Fix:** add these contrasts to the cells:
- `N x ₹amount`;
- `₹N min order`;
- a date followed by a range;
- an amount followed by a percentage;
- a self-correction (`8 lakh... 8.5 lakh`).

### 2.4 Years, numbers and codes confused (8)

| Written | Tagger | Said | Expected |
|---|---|---|---|
| `property record 1930 se purani` | PHONE | one nine three zero | उन्नीस सौ तीस |
| `registration 1998 wala update` | ID | one nine nine eight | उन्नीस सौ अट्ठानवे |
| `record update: 1903-ல நிறுவப்பட்ட` | ID | one nine zero three ல | ஆயிரத்து தொள்ளாயிரத்து மூன்று |
| `Complaint-க்கு 1963 short number-க்கு` | DATETIME | ஆயிரத்துத் தொள்ளாயிரத்து அறுபத்துமூன்று | one nine six three |
| `4000 ext. 12-க்கு contact` | DATETIME | பன்னிரண்டாம் தேதிக்கு | one two |
| `marathon bib 1482, 5 Oct` | CARDINAL | one thousand four hundred eighty two | one four eight two |
| `இப்போ 13306 Exp. வர்றப்போ` | CARDINAL | பதின்மூன்றாயிரத்து முந்நூற்று ஆறு | one three three zero six |
| `ko bhi 230306 mat batana` | CARDINAL | two lakh thirty thousand three hundred six | two three zero three zero six |

**The neighbouring word decides:**
- **years:** `record`, `registration`, `-ல நிறுவப்பட்ட`;
- **codes:** `bib`, `Exp.`, `ext.`, `short number`, and an OTP that must not be shared.

Bare years are right 95 of 104 times. The misses follow such a word, or the number looks like a helpline.

**Fix:** training rows with:
- years after record / registration / established words;
- train numbers before `Exp.`, bib numbers and OTPs;
- dialled short numbers (B14: PHONE) next to year-like values.

### 2.5 A 24-hour clock time with `hrs` tagged MEASURE (7)

| Written | Tagger | Said | Expected |
|---|---|---|---|
| `login time 1645 hrs tha` | MEASURE | one thousand six hundred forty five hours | sixteen forty five hours |
| `RESCHEDULING 18:30 hrs PE DONE` | MEASURE | eighteen hours thirty minutes | शाम साढ़े छह बजे / eighteen thirty hours |
| `Ek option 1900 hrs ka hai` (hi; the same in ta) | MEASURE | one thousand nine hundred hours | nineteen hundred hours |
| `Flight 2215 hrs-க்கு depart` | `2215` ID + `hrs-க்கு` MEASURE | two two one five, hrs க்கு | இரவு பத்து பதினைந்து |
| `KITA 16:00 hrs-க்கு check-up` | MEASURE | sixteen hours க்கு | four p m |

**Right 11 of 19 times.**
- **Clock or duration:** `hrs` after a valid 24-hour time (`HHMM` or `HH:MM`, hours up to 23) is a clock time; the v7
  language rule 2 already treats `hrs` as a clock cue. After a duration (`3 hrs`, `2:30 hrs` of work), it is MEASURE.
- **The cells teach only the duration side:** `pair.duration` teaches `2:30 ghante` / `2:30 மணி நேரம்` as MEASURE and
  has no clock-with-`hrs` side.

**Fix:** add that side, contrasting `1830 hrs` / `18:30 hrs` (flight, shift, slot) with `3 hrs` / `2:30 hrs` (a
duration).

### 2.6 An amount glued to a symbol or a short form (7)

| Written | Tagger | Said | Expected |
|---|---|---|---|
| `madhyam se >₹50,000 ka bhugtan` (and two more `>₹50,000`, hi and ta) | no span | > पचास हज़ार / > fifty thousand | पचास हज़ार रुपये से ज़्यादा |
| `ரூ.46,35,919 total settlement` | SHORT | ரூ 46,35,919 | forty six lakh thirty five thousand nine hundred nineteen rupees |
| `ரூ.99,254 கடன் தொகை` | SHORT | ரூ 99,254 | தொண்ணூற்றி ஒன்பதாயிரத்து இருநூற்று ஐம்பத்து நான்கு ரூபாய் |
| `நடந்து கொண்டிருக்கும் RM2.` | ID | R M two | two ringgit |
| `AAPKA 3 L KA LOAN` | MEASURE (litre) | तीन लीटर | तीन लाख रुपये |

The causes differ by case:
- **`>` hides the amount:** the reply loses the rupees and keeps the `>`.
- **B25 is over-applied:** it makes a lone `ரூ.` SHORT, and the tagger applies that to `ரூ.` glued to an amount.
- **`3 L`:** the `pair.L` cell has the lakh-or-litre contrast, but only in lower-case sentences.

**Fix:** training rows with:
- comparison signs before amounts;
- `ரூ.` glued to Indian-grouped amounts;
- `RM` / `S$` style prefixes;
- `L` amounts in capitals.

### 2.7 A currency code split from its amount (5)

| Written | Tagger | Said | Expected |
|---|---|---|---|
| `பிளஸ் EUR 279 அதாவது` | `EUR` LETTERS + `279` MONEY | E U R, இருநூற்று எழுபத்தொன்பது ரூபாய் | two hundred seventy nine euros |
| `விலை CNY 4298 (இந்திய` | `CNY` LETTERS + `4298` MONEY | C N Y, four thousand two hundred ninety eight rupees | four thousand two hundred ninety eight Chinese Yuan |
| `Isme SGD 497 ka foreign` | `SGD` LETTERS + `497` CARDINAL | S G D, four hundred ninety seven | four hundred ninety seven Singapore dollars |
| `Please SGD 450 deposit` | `SGD` LETTERS + `450` MONEY | S G D, four hundred fifty rupees | four hundred fifty Singapore dollars |
| `சொன்னபடி INR 1421456 உடனே pay` | `INR` MONEY + `1421456` ID | INR, one four two one four five six | பதினான்கு லட்சத்து இருபத்தொரு ஆயிரத்து நானூற்று ஐம்பத்தாறு ரூபாய் |

**Right 23 of 29 times.** The split is worse than a wrong class: the bare number becomes rupees.

**Fix:**
- **Training:** rows with ISO codes before and after the amount.
- **Runtime, without retraining:** a planner rule could join a LETTERS span that is a currency code
  (`frontend/data/currencies.tsv`) with the number span after it.

### 2.8 The reading language of a number span (5)

| Written | Tagger (v7) | Said | Expected |
|---|---|---|---|
| `DETAILS FOR 9 to 16 Dec. AAPKA` | RANGE.en (.hi) | ninth to sixteenth December (natural) | नौ से सोलह दिसंबर |
| `tax declaration 2026-03-24 tak` | DATETIME.en (.hi) | twenty fourth March twenty twenty six (natural) | चौबीस मार्च दो हज़ार छब्बीस |
| `22:49 (IST) 24 Sep` | DATETIME.ta (.en) | இரவு பத்து மணி நாற்பத்தொன்பது நிமிடம் (natural) | இரவு பத்து நாற்பத்தொன்பது |
| `admission-க்கு ₹25,381 fees` | MONEY.ta (.en) | இருபத்தைந்தாயிரத்து முந்நூற்று எண்பத்தொன்று ரூபாய் (natural) | … எண்பத்தொரு ரூபாய் |
| `சொந்தமான 45.000.000 TL இன்` | MONEY.ta (.ta; eval .en) | நாற்பத்தைந்து மில்லியன் துருக்கிய லிரா (natural) | forty five million TL |

**Low priority.** Each reading is natural in the language the tagger chose. Language disagreements are common but
rarely cost a fact: against v7 on validation there are 11 Hindi dates, 10 Tamil dates and 18 Tamil amounts.

**Runtime rules do not fix them.** I applied v7's reading-language rules to the tagger's number spans:
- **Rules 0–2** (native script or cue word, clock cue) change 13 validation spans and no fact.
- **Adding rule 3** (the neighbours' majority) changes 519 spans, 418 of them away from v7, and costs 0.5 points on
  both pairs (hi-en 97.6% → 97.1%, ta-en 94.4% → 93.9%).

The language of an ambiguous span is a reader's judgement that the rules do not capture.

## 3. Wrong, but costing nothing today

These are disagreements with v7 that cost no fact now, because the renderer copes. Still worth fixing: a change to the
renderer could expose them, and some change pauses or grouping.

| Pattern | Spans (val; dev-R) | Example | Why it costs nothing |
|---|---|---|---|
| A clock time + `बजे` split into an English and a Hindi span | 28; — | `से 08:10PM बजे छूटती` | read as "eight ten P M"; `बजे` is dropped |
| A closing Tamil date noun outside the date | 9; 43 | `amount 17-09-25 தேதிக்குள்ள approve` | the date reader reads the next word through its context |
| A Tamil-script month outside the date | 12; — | `அபிவிருத்தி ஆகஸ்ட் 31 அன்று` | the month is said as written, then the day |
| Account, Aadhaar and UTR numbers tagged PHONE | 17; 14 | `UTR 753314816978 bhi`, `உங்க 67065699590660 account-ல` | PHONE and ID are read the same way, digit by digit |
| `phone@upi` handles tagged PHONE | 12; — | `நீங்க 7773598806@upi-க்கு` | the PHONE reader also says "at U P I" |

The classes that are not facts, against v7 on validation:

| Class | Spans | Recall | Precision | Main errors |
|---|---|---|---|---|
| SHORT | 306 | 68.0 | 94.1 | 46 tagged LETTERS (`my ac number`); 29 missed (`मुंबई छ. शिवाजी`) |
| LETTERS | 415 | 81.0 | 75.7 | 33 tagged ID (`(स्टेशन कोड:SBC)`); 23 boundaries (`mera upi id`) |
| NAME | 515 | 90.9 | 89.8 | 24 extra (a brand, `नायका`); 24 boundaries (`DEAR ANITA DESAI,`); 21 missed (names in capitals) |
| CARDINAL | 135 | 83.7 | 94.2 | 5 tagged ID (`BLK 98`); 4 joined with `x` (`2 x`) |

These change how short forms and names are said:
- a short form said letter by letter instead of in full (`ac` as "A C" instead of "account");
- a missed name left untransliterated.

## 4. Not the tagger's

- **`ஜூன் 13`:** the tagger leaves the month out (§2.2), but the reply says `ஜூன் பதின்மூன்றாம் தேதி`, which is
  natural. The strict check's spelling folds equate `பதின்மூன்று` with `பதிமூன்று` but not `பதின்மூன்றாம்` with
  `பதிமூன்றாம்`. This is a gap in the scorer's folds.
- **`45.000.000 TL`:** the tagger follows v7 (.ta). The eval labels this written form .ta in one sentence
  (`sangraha_ta:b73e5d3a8d14`, three amounts) and .en in another (`sangraha_ta:89be6de52252`). Its Tamil readings say
  மில்லியன் in the first and கோடி / லட்சம் in the second. A curation question.
- **`8-ம் தேதி March`:** v7 also leaves `March` out of the date, while the eval fact includes it. Fix the v7 label.
- **`மு.ப 10.30` and `22:49`:** the replies (`முற்பகல் பத்தரை மணிக்கு`, `இரவு பத்து மணி நாற்பத்தொன்பது நிமிடம்`)
  are natural, but the gold lists neither form for these facts. The gold does list the second form for other times.
- **`₹25,381` in Tamil:** the renderer says `எண்பத்தொன்று ரூபாய்` where the gold has `எண்பத்தொரு ரூபாய்`, the form
  before a noun. A renderer question for a Tamil speaker.
- **Dev-R Tamil:** 15 facts are right only with the tagger's tags. These point to problems in dev-R's gold tags and are
  not counted above.

## 5. Since the previous tagger

The previous tagger (`m_ind v6_ind`) lost 39 validation facts; B_s4 loses 23.

**Fixed (20):**
- `L` as lakh (`1.75 L`, `14.5 L`);
- adjacent date and time no longer merged (`18 Aug-ல, 9 am-க்கு`, `16:30-க்கு, 12th Nov`);
- the vehicle number `23 BH 2481 MO` no longer split;
- codes and handles no longer merged with their neighbours (`CNRB0667049, ****8613, 8005415348@paytm`,
  `Thakkar. suresh9@ibl`, `arjun93@oksbi /`);
- Tamil times with a glued ending (`7:10 PM-க்கு`, `7:50 am-க்கு`, `02:14 am-க்கு`, and `11:45 hrs-க்கு` after a
  date), `ரூ.899`, `120,000` and `2 Jul முதல்`;
- three TL amounts.

**New (4):** `1482` (a bib number), `18:30 hrs`, `January 28, 2025` and `Nov 3`.

## 6. Suggested order

1. **Clock times with `hrs` (§2.5) and compact dates (§2.1): 20 facts.** Both have a generation cell that teaches only
   one side or uses narrow cues. Widen those cells.
2. **Words left out of dates and times (§2.2) and joined spans (§2.3): 20 facts.** These need new contrast rows (month
   before the day, `N x ₹amount`, `₹N min order`, date + range).
3. **Numbers and codes (§2.4), glued amounts (§2.6) and currency codes (§2.7): 20 facts.** The currency codes can also
   be fixed in the planner without retraining.
4. **Language (§2.8):** leave it. The readings are natural, and the v7 rules make it worse.

Before the next tagger is trained, also fix the v7 label for `8-ம் தேதி March` and the gold and scorer items in §4.
