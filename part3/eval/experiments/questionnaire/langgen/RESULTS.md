# langgen: results per language (30 Nov 2026; Bhojpuri and the 1 Dec fixes: section 7)

Seven languages generated from open models' answers alone (no hand-written rule): Hindi, Tamil, Telugu, Kannada (the
designed rounds 1-12 and the dynamic rounds A-E), Bengali, Gujarati, Malayalam (the designed rounds, then the dynamic
rounds A-C, cluster models only). Every figure below is of the generated language; the shipped Hindi and Tamil are the
hand-written rule sets, shown for comparison. How each figure was made, and its limits, follows each table.

## 1. Accuracy against gold (Hindi, Tamil only)

Strict facts (an accepted reading said, no forbidden one; `hi_ta_decode`, gold tags), the generated language after the
dynamic rounds:

| | validation | dev-R | hand-written rules, validation | hand-written rules, dev-R |
|---|---|---|---|---|
| Hindi | **96.4** | 96.9 | 97.9 | 97.2 |
| Tamil | **92.3** | 89.5 | 96.2 | 91.8 |

By class on validation:

| | dates / times | money | ranges | ID | phone | email |
|---|---|---|---|---|---|---|
| Hindi | 95.4 | 95.0 | 89.5 | 100 | 100 | 96.3 |
| Tamil | 84.2 | 91.1 | 81.6 | 99.2 | 100 | 97.3 |

Limits: validation has been read once per round (about 14 reads over rounds 1-12 and A-E), so it is no longer untouched;
the test split has never been read for langgen. Most of Tamil's gap to the hand rules is documented answer-against-gold
disagreement kept on purpose (dates with a year, one-decimal lakh amounts; README).

## 2. Telugu: real-text value check (no gold set)

Held-out Telugu sentences (never asked), the value kept in the reading (`telugu_eval`): amounts **93%**, times **96%**.
The Telugu-specific pipeline that built the shipped `rules/te`: 99% / 97%.

## 3. Reference-free checks (all seven)

| | held-out designed forms: digit left / script / value said / currency / mark | number core = a model's reading, 0-100 | same, large numbers |
|---|---|---|---|
| Hindi | 100 / 100 / 100 / 100 / 4 of 4 | 100% | 97% |
| Tamil | 100 / 100 / 100 / 100 / 4 of 4 | 100% | 80% |
| Telugu | 100 / 100 / 100 / 100 / 4 of 4 | 100% | 92% |
| Kannada | 100 / 100 / 100 / 100 / 4 of 4 | 100% | 86% |
| Bengali | 100 / 100 / 100 / 100 / 4 of 4 | 98% | 86% |
| Gujarati | 100 / 100 / 100 / 100 / 4 of 4 | 98% | 81% |
| Malayalam | 100 / 100 / 100 / 100 / 4 of 4 | 100% | 72% |

Held-out designed forms: 78 seeded forms never asked (`heldout.py`). The checks catch a broken or English reading, not a
plausible wrong one. Number core: for every number the models were asked (215 per language, plus large numbers in Indian
grouping), whether the core's reading is one some model gave; the core may still pick a wrong one (section 4). The real
text's held-out half (Hindi, Tamil; never asked by the dynamic rounds): 0 of 486 and 0 of 267 forms flagged.

## 4. Judged sample: accuracy by reading the output (all seven)

30 written forms written for this check (not asked, not from an eval set: times 12- and 24-hour, dates, plain, decimal,
Indian-grouped, lakh / crore and foreign amounts, ranges, percent, measures, a phone number, a code, an ordinal, a
duration; `judge_forms.py`), rendered by each generated language and judged by Claude (not a native speaker):
1 = correct and natural, 0.5 = value right but a native would say it otherwise, 0 = value wrong or misleading. Every
judgement with its note: `judged_30nov.csv`. Nothing from it went back into the rules.

| | judged score | fully correct | wrong values | gold accuracy (validation) |
|---|---|---|---|---|
| Hindi | 93.3% | 26 / 30 | 0 | 96.4 |
| Tamil | 88.3% | 24 / 30 | 1 | 92.3 |
| Telugu | 88.3% | 24 / 30 | 1 | – |
| Gujarati | 88.3% | 23 / 30 | 0 | – |
| Malayalam | 86.7% | 22 / 30 | 0 | – |
| Bengali | 85.0% | 21 / 30 | 0 | – |
| Kannada | **73.3%** | 15 / 30 | 1 | – |

Calibration: on Hindi and Tamil the judged scores are 3-4 points under the gold accuracy, in the same order, so the
judge is a little strict; a rough gold-equivalent for the others is 3-4 points higher (Telugu, Gujarati about 92,
Malayalam 90, Bengali 88, Kannada 77). The judge is weakest on fine naturalness in Kannada, Malayalam and Gujarati; a
native check of `judged_30nov.csv` would settle these figures.

Where the points went, most to least:
1. **Number words of the core (the most serious):** Bengali 65 ষাট পাঁচ for পঁয়ষট্টি, Gujarati 47 ચાળીસ સાત for
   સુડતાળીસ, Kannada's hundreds composed (ನಾಲ್ಕು ನೂರು for ನಾನೂರು, ಮುನ್ನೂರು, ಐನೂರು: most of Kannada's loss),
   Malayalam 400 നാല് നൂറ് for നാനൂറ്. Likely general causes: the decade composition rule promotes compositional
   answers over irregular fused numbers; irregular hundreds are never asked directly.
2. **Three wrong values:** Tamil 11:05 pm said with the morning word, Kannada 6:00 am with the evening word, Telugu 18:00
   said 'eighteen seven' (a next-hour slot matched in the 24-hour template).
3. **Correct but not native:** the part of the day inside a time range ('4 to evening 6', most languages); 24-hour
   times kept as written; 'point' readings where the language has an idiom (ढाई किलो, সাড়ে তিন লাখ, ಮೂರೂವರೆ ಲಕ್ಷ).
4. **Smaller:** an ordinal day with no date word (మార్చి మూడవ, ಮಾರ್ಚ್ ಮೂರನೇ), Kannada's ರಿಂದ written apart from the
   number, the Gujarati ordinal ત્રણમી for ત્રીજી, the month misplaced in a Malayalam date range.

## 5. A model round trip is not a quality check (negative result)

`roundtrip.py`: the three cluster models read each generated reading of the 78 held-out forms back to a written value.
On Hindi and Tamil it cannot tell the gold-validated hand rules from the generated ones (values recovered by the
majority: Hindi 82% hand, 80% generated; Tamil 69% hand, 78% generated); the readers mis-transcribe correct spoken
amounts (आठ लाख इक्यासी हज़ार पाँच सौ अट्ठाईस रुपये, ₹8,81,528, came back as ₹8,12,528). The new languages' figures
(Bengali 74%, Gujarati 65%, Malayalam 78%, Telugu 78%, Kannada 77%) measure the readers, not the readings.

## 6. What it took

| | questions asked | dynamic rounds | GPU |
|---|---|---|---|
| Hindi, Tamil, Telugu, Kannada | designed rounds 1-12 + dynamic A-E (hi 67, ta 87, te 25, kn 43) | to convergence | rounds 12 and A-E about 1.2 h |
| Bengali, Gujarati, Malayalam | about 630 designed + dynamic (bn 30, gu 60, ml 32) | A-C, D empty | about 2.1 h |

Answers from Sarvam-M, Gemma-4-E4B and Qwen3.8-27B on the cluster (rounds 1-11 also Gemma-4-31B and DeepSeek-V3.2
through an API). Ledger `outputs/questionnaire/campaign.json`: 16.4 of 20 GPU-h used.

## 7. Bhojpuri, and two general fixes (1 Dec 2026)

**Bhojpuri** (`bho`, Devanagari, Indo-European; ISO 639-3) was run with the method unchanged: the designed rounds
(1-6, 8, 10, 12; 1,260 questions), then the dynamic rounds until no trigger yields a question: A 21 (15 split, 6
audit), B 16 (12 split, 4 audit), C empty. Answers from the cluster models only (Sarvam-M, Gemma-4-E4B, Qwen3.8-27B;
high queue; 1.4 GPU-h by the ledger's used seconds); built together with the other seven, so it could borrow from
Hindi, Bengali and Gujarati (nothing was borrowed: its own splits were not decided by its relatives either).

The Bhojpuri gold (`bhojpuri-part-3/final.jsonl`, outside this repo: 929 synthetic replies, 654 validation / 275 test,
tagged hi-en with Hindi tags) has **provisional Hindi-proxy readings**, so it favours Hindi wording by construction.
Read in the bho-en pair (`pair_eval.py`: the gold tags relabelled to Bhojpuri, the planner and the span renderer,
`hi_ta_decode`'s strict check), validation, strict facts:

| | all | dates / times | money | ranges | ID | phone | email |
|---|---|---|---|---|---|---|---|
| generated Bhojpuri, designed rounds, before the core fix | 62.1 | 37.2 | 38.3 | 42.3 | 100 | 100 | 100 |
| generated Bhojpuri, final (core fix, years, rounds A-B) | **68.8** | 43.6 | 63.3 | 51.9 | 100 | 100 | 100 |
| the hand-written Hindi rules read as Bhojpuri (hi-en) | 81.2 | 68.0 | 76.7 | 65.4 | 100 | 100 | 100 |

Validation was read four times (designed rounds; the core fix; the year fix, unchanged; rounds A-B, unchanged); the
fixes came from the answers (below), not from the gold. **The test split has not been read** (a final read is the
user's call). Where the 57 facts the Hindi rules get and Bhojpuri misses go:
- **times (31):** the gold's साढ़े ग्यारह बजे, सवा बारह बजे, बजकर; the Bhojpuri answers say ग्यारह बजे तीस मिनट (the
  साढ़े reading had one vote of about 20). An answer-against-gold disagreement, left to the answers.
- **the answers' weak number words (26, through years, amounts and ranges):** 67 साठ सात, 93 त्र्याण्णव (Gemma's Marathi
  word), 76 सताह, 41 चालीस एक, 28 अईसतीस, 95 spelled पंचानवे (the gold accepts only पचानवे). Three small models
  rarely agree in Bhojpuri (most numbers 41-99 have three different answers); no general rule picks the right word
  where no two models give it.
- Both systems lose every 20xx year: the gold accepts only दू हज़ार; two of three models say दो for 2.

Reference-free checks (as section 3): held-out designed forms digit left 100 / script 85 / value said 100 / currency
89 / mark 4 of 4 (the script share: English digit words for codes, RIME_CODES=en; currency: the answers' scaled
template has no rupee word); check numbers 4 / 4. Judged sample (section 4's 30 forms and rubric, Claude, not a native
speaker; `judged_1dec.csv`): **80.0%**, 18 / 30 fully correct, no wrong value; the half points are बजे तीस मिनट where
साढ़े / बज के is usual, 24-hour times kept, Hindi दो for Bhojpuri दू, दशमलव for lakh / crore and kg.

**Fix 1, the number core (general; `core.select_numbers`).** Section 4's main error, the decade rule promoting composed
answers over fused words, is fixed for any language: a decade takes the 'tens word + unit' pattern only when at least
half of the models' answers for it compose; in a decade whose answers mostly give each number its own word, a composed
winner gives way to an own word two models gave, and the decade is never rewritten into the pattern; a reading made of
agreed words must add up to its number (चालीस चार for 34, साठ साठ for 66, सात सौ छहत्तर for 76 are dropped); a number's
other spellings offered for it are its own; a number every answer of which says another value is read as tens + unit.
0-100: Hindi, Tamil, Telugu, Malayalam unchanged; Kannada 2, Bengali 14, Gujarati 16 numbers changed (Bengali 65
পঁয়ষট্টি, 62 বাষট্টি, 94 চুরানব্বই; Gujarati 41-43 એકતાલીસ ..., 68 અડસઠ, 77 and 87 tens + unit instead of 717 / 807);
Bhojpuri = the Hindi word for 88 of 101 numbers (70 before). In the 30 Nov judged sample this moves Bengali item 30 to
1 (86.7%); Gujarati 47 is now one word but not the usual સુડતાળીસ (still 0.5).

**Fix 2, years per century (general; `shapes`, `emit`, `langlib.lg_year`).** For 1998 and 1947 the models say
उन्नीस सौ अट्ठानवे (Hindi 8 of 8 answers, Bhojpuri 4 of 4), a shape langgen did not know ({Y} cardinal, {YP} bare
pairs), so 19xx years were read एक हज़ार नौ सौ अट्ठानवे, which no model said. A {YH} slot (the century, the language's
hundred word, the rest) and a year decision per century asked: Hindi and Bhojpuri read 1100-1999 in hundreds, 10xx and
20xx cardinal; every other language reads years as before (Tamil, Telugu: cardinal for both centuries).

**Part 3 pairs.** Bhojpuri ships as `frontend/renderer/rules/bho` outside the rule book's registry, read only for a
bho-en reply (an explicit hint), so the Hindi and Tamil outputs are byte-identical on validation and dev-R; an
English-only reply (`en-en`) reads every fact in English (`docs/components/frontend.md`, "Opt-in options").

### 7b. Bhojpuri from real text (1 Dec, second pass)

A teammate's Bhojpuri study (29 Nov; `eval/experiments/bhojpuri/`, report kept outside the repo) mined the Vaani
transcripts (201,767 human-written Bhojpuri transcripts, licensed) for **real spoken forms of written numerals**: a
number table (`inputs/bho_number_table.csv`, the counts only) and a pool of 239 real written forms with the
transcribers' own readings, split into an asked half (114 + 12 years) and a held-out half (125 + 12 years). It found the
models drift to Hindi exactly where Bhojpuri differs: two is दू (2,035 numeral-context hits against दो 148), six छौ / छो,
a bare hundred सौ. Langgen now uses that evidence, with rules fixed before the held-out half was read:

- **Real text decides a number where it is decided** (`core.real_numbers`): spelling variants pooled, the top pool with
  >= 5 hits and >= 1.5 times the next; it decides 2 दू, 6 छौ, 100 सौ (nothing else differs from the answers). Only the
  decided values change: compounds the models were asked keep their reading (2000 दो हज़ार).
- **Number words borrow from related languages** (`borrow.number_prior`): a number the language's own answers do not
  decide (no reading two models agree on) takes ALPHA votes from a relative's decided reading, only when one of its own
  models offered that word; number decisions stay out of relatedness. Bhojpuri 28 अट्ठाईस, 41 इकतालीस, 83 तिरासी,
  97 सत्तानवे; every other language's 0-100 unchanged.
- **A written native currency word is said as written** (`langlib.lg_cur`, as the hand-written Hindi rules do): 15
  रुपिया is पंद्रह रुपिया, not रुपया. All generated languages; no change unless the reply writes the word in its script.
- **A quarter template must say its fraction** (`core.learn`): Sarvam read 3.25 as तीन दशमलव पाँच, which made every
  x.25 read x.5; dropped (Bhojpuri only; every other language's quarters unchanged).
- Consistency fixes the override needed: answers still fill a slot in their own word (दो बजे fills {H}), and the
  hundred word is found over 200-900 (the 19xx hundreds shape survives दू).

Real written forms, generated Bhojpuri against the Hindi rules read as Bhojpuri (`real_check.py`; `top`: the number
words of the transcribers' most frequent reading; unit words the reply writes left out):

| | asked half (tuned on) | held-out half (read once) |
|---|---|---|
| Hindi rules read as Bhojpuri | 69.8 | 62.8 |
| generated Bhojpuri, first pass (section 7) | 72.2 | - |
| generated Bhojpuri, real text | **91.3** | **85.4** |

Held-out by family: amounts 78.7, counts 96.8, durations 100, times 90.9, years 50.0, quantities 0 of 2. What it still
misses: two inside compounds (दू सौ चार, दू हजार; real years split, 8 दो : 7 दू over both halves), colloquial forms with
1-2 corpus hits (बारह सौ for 1,200, हजार without एक), 76 सताह (a weak core word no relative could fix), डेढ़ / ढाई
(no model gave them) and one 10:30 साढ़े दस.

The Bhojpuri gold (validation, fifth read; partly circular: its दू / छौ / सौ come from the same table): 68.8 -> **73.4**
(dates / times 50.0, money 66.7, ranges 67.3); the Hindi rules 81.2.
