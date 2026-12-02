# langgen: one questionnaire pipeline for any language (29 Nov 2026)

The Telugu rounds (`telugu*.py`, about 4,300 lines) built a renderer language from model answers, but the code is
Telugu's: its script, its words, its repairs, and it wrote the old regex rule book, which a translator then carried
into the span renderer. `langgen` is the same idea written once for every language, aimed at the final system (the
span renderer, `frontend/renderer/rules/<lang>/`):

| Stage | Module | Language-specific input |
|---|---|---|
| spec | `spec.py` | name, script, Unicode block, digit zero (facts, no linguistic knowledge) |
| questions | `ask.py` | none: the same designed questions for every language (`inputs/lg_<code>.jsonl`) |
| answers | `job.py` / `openrouter_gen.py` (shared) | — |
| checks, decisions, number core, reading shapes | (next) | — |
| emitter | (next) | writes `rules/<code>/language.star` and a generated number core |

No question comes from an eval set: instance questions are designed written forms (digits, ₹, English abbreviations)
whose meaning is known, so an answer is aligned against that meaning.

## Pre-registered test (written 29 Nov, before any answer of this round was read)

Question: is the pipeline general, or does it only work for Telugu?

1. **Same code.** Hindi, Tamil, Telugu and Kannada are built by the same code; the only per-language input is `spec.py`.
2. **Number core.** For Hindi and Tamil, the generated `cardinal(n)` is compared with the hand verbalisers
   (`verbalisers/hindi.py`, `tamil.py`) on the check numbers (never used to build the core) and 500 seeded random
   numbers, with the scorer's spelling folds (`eval.scoring.text.appears_in`). Pass: ≥ 90% equal for each language.
3. **End to end on gold.** A Hindi and a Tamil language built from the answers alone replace the hand-written ones (a
   separate rules root; the hand rules are never read), and the bench's `spans@decode` facts are scored on
   **validation** (gold tags, strict text verdict, the scorer of 2000c7a7). Reported next to the hand rules (97.9 /
   96.2). Pass: ≥ 75% of facts for both pairs. Any later round is tuned on dev-R and real text only; validation is
   read once per round.
4. **Telugu.** The generic Telugu is compared with the current Telugu (rounds 1-17) on the Telugu held-out forms
   (reference-free value checks, `telugu_eval`). Pass: within 5 points on amounts and times.
5. **Kannada** has no gold and no earlier round: reported with reference-free checks only (value kept, script share, no
   digit left); no pass mark.

## Round 1 results (29 Nov)

Models: Sarvam-M, Gemma-4-E4B (cluster), Gemma-4-31B, DeepSeek-V3.2 (OpenRouter ids `google/gemma-4-31b-it`, `deepseek/deepseek-v3.2`;
open weights; $0.45 for 4 languages), Qwen3.8-27B
for Telugu and Kannada only (its Hindi / Tamil job was still queued). 393 questions per language; about 1.9 GPU-h.

| Pre-registered test | Hindi | Tamil | Telugu | Kannada |
|---|---|---|---|---|
| 1 same code (only `spec.py` differs) | yes | yes | yes | yes |
| 2 number core = hand verbaliser, check + 500 random numbers (pass 90%) | **97.7%** pass (every miss is 79 उन्यासी / उनासी, two valid spellings) | **74.6%** fail | — | — |
| 3 validation strict facts, generated language replacing the hand one (pass 75%; hand rules in brackets) | **95.8%** pass (97.9) | **83.6%** pass (96.2) | — | — |
| 4 Telugu held-out, value kept & clean, against rounds 1-17 (pass: within 5 points) | — | — | times **93%** (97) pass; amounts **87%** (99) fail | — |
| 5 held-out designed forms, reference-free (no digit / script / value said) | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |

Per class on validation: Hindi dates / times 94.2, money 92.7, ranges 90.5, IDs and phones 100; Tamil money 89.3, IDs
94.6, phones 92.2, dates / times 63.4, ranges 65.0. Dev-R (the tuning set) before the read: Hindi 94.1 (hand 97.1), Tamil
76.8 (hand 90.5).

Honest notes on the protocol:
- Test 2 is not blind any more: the core's constraints below were designed while reading the differences the core
  check prints (against the hand verbalisers). They are stated for any language and use no reference, but they were
  chosen with those differences in view.
- Validation was read once, after the last change to the Hindi and Tamil languages. Two later changes (word stems, the
  Telugu comparison) were checked on Telugu's held-out forms and dev-R only.
- Dev-R was used for smoke tests and for one fix (a money fact says its currency when the reply writes none).

What the round found:
- **Weak models make a majority wrong, and the fixes generalise.** Constraints that hold in any language replaced
  Telugu's hand-written repairs:
  - two numbers never share a reading, and two decades never share a tens word;
  - a decade's 'tens word + unit' pattern is preferred where most of it follows it;
  - models are weighted by how often they agree with the others (no gold);
  - a scale group must not hold another scale's word or start with another number's word;
  - a group's form gains support from its use inside the other answers. This was the decisive signal: Tamil hundreds
    are fused in context 30:0 when models say them apart alone;
  - a scale fuses its counts alike;
  - combining forms are learned from what precedes more words (லட்சத்து);
  - a compound count reuses its unit's group (மூவாயிரம்).

  With the three weakest models alone, the Telugu 0-99 core went from 84 to 99 of 100 words.
- **Designed forms carry their writer's order.** Dates written day first (15 Nov) are read day first by the models (Tamil
  9:2), though Tamil says the month first: most of Tamil's date loss. The next round asks each date in both written
  orders; a language with a fixed order makes the readings converge, mirroring models do not.
- **Real text writes words with endings.** Telugu news writes రూపాయల, గంటలకు; the common start of the agreed spellings
  as a lexicon stem (రూపాయ, గంట, the same stems Telugu rounds 5 and 17 reached by hand) took Telugu amounts from 41% to
  100% clean.
- **The renderer needed one generalisation.** Script ranges were hard-coded in 8 places for Hindi, Tamil and Telugu; one
  table of the Indic blocks (`frontend/renderer/scripts.py`) replaced them, with outputs byte-identical on validation and
  dev-R. Kannada then ran with no engine change.

Open:
- Tamil numbers (crore before more words கோடியே, counts ending in 1 before a fused scale), dates in both orders, Tamil
  and Kannada morphology (fused range joiners: ಲಕ್ಷದಿಂದ, -லிருந்து; endings after codes).
- Telugu real-text amounts (scale words with endings).
- Qwen's Hindi and Tamil answers.

## Rounds 2 and 3 (29 Nov)

Questions designed after reading round 1's results (never from an eval set): **round 2** asks each date in both
written orders (15 Nov / Nov 15), 24-hour times (16:00), 'from X to Y' ranges, big numbers written with Indian grouping
and a scale hint (2,00,00,000 (2 crore)), and one direct question (day or month first). **Round 3** asks 24-hour times
'the everyday 12-hour way, with the part of the day where one is used', and dates written with ordinals and alone
(15th November, the 22nd). Answers: Sarvam-M (cluster), Gemma-4-31B and DeepSeek-V3.2 (OpenRouter, $0.16 for both
rounds); Qwen3.8-27B's round-1 Hindi and Tamil answers also came in. GPU accounted 12.29 / 15 h.

What changed, the same code for every language:
- **Date order from departures, not counts.** A reading in the written order may only mirror the writing; one that
  departs from it (written day first, said month first) cannot. Departures from >= 2 models, >= 3 and twice the other
  way, decide the order. Tamil 13 : 0 (two models), Telugu 5 : 0, Kannada 5 : 0 -> month first; Hindi none -> day first
  (its round-1 template). The direct question was useless: every model said 'day' for every language.
- **Day form.** A word that starts like the day's cardinal and ends otherwise, the same (cut, suffix) on >= 2 days
  and >= 3 times, is the language's day form: Tamil இரண்டு -> இரண்டாம் (மார்ச் இரண்டாம் தேதி), Kannada -ನೆ. It is a
  slot ({DA}); before a written date noun the day takes it where the answers put it there.
- **am / pm letters are a slot.** Literal runs that only one of am / pm has, ending like a run of the other (பி எம் /
  ஏ எம்), are the letters; before this a template learned from a pm form said 'P M' for 11 am.
- **The part of the day over the letters.** Where >= 3 readings say a time with a part-of-day word, am / pm times use
  it: the hour -> part map and where the word goes are learned from 24-hour forms, whose writing shows no part. The
  position is learned per part (Telugu says the evening and night words before the hour, the morning word after).
- **A template must carry the meaning's values** (a day slot for a day, a year slot for a year): a reading made only
  of English words in the script (ट्वेंटी सेकंड for '22nd') no longer wins.
- **Spelling variants pool.** Four models spelling 95 four ways (पंचानवे, पचानवे, पिचानवे) lost to one model's नब्बे
  पाँच once Qwen's Hindi joined; a reading now takes half the support of its weaker one-edit variants (from the
  answers, not from pattern boosts, and only weaker ones, so a spelling between two words is not their sum).

| | Hindi | Tamil | Telugu | Kannada |
|---|---|---|---|---|
| dev-R strict facts (tuning set; round 1 in brackets) | 93.9 (94.1) | **85.2** (76.8) | — | — |
| validation strict facts, read once for rounds 2-3 (round 1; hand rules) | 95.8 (95.8; 97.9) | **87.6** (83.6; 96.2) | — | — |
| number core = hand verbaliser (test 2) | 97.7 | 74.6 | — | — |
| Telugu held-out, value kept & clean (round 1; rounds 1-17) | — | — | times 93 (93; 97), amounts 86 (87; 99) | — |
| held-out designed forms: no digit / script / value | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |

Tamil validation per class: dates / times 81.2 (63.4), money 89.9 (89.3), IDs 94.6, phones 92.2, ranges 65.0 (65.0).
Hindi dates / times 94.6 (94.2), ranges 89.5 (90.5).

Notes:
- The held-out 'value said' check counted only cardinals; it now also accepts the language's ordinal and day form
  (Tamil and Kannada dates read with day forms had dropped it to 83 / 85%).
- Tamil's number core misses are two conventions, both used in Tamil: கோடி / கோடியே before more words (the models
  split by model: Sarvam and Gemma-E4B கோடியே, the other three கோடி) and spaced / fused tens (முப்பத்தி ஏழு /
  முப்பத்தேழு; the gold itself writes the spaced one). Left to the majority.
- Tamil ranges: the dev-R range fixes (93.3) did not carry to validation (65.0); validation was not opened to see why.

## Rounds 4-6 (29 Nov): thin classes, and readings in context

Each round asks designed forms (seeded values, chosen by structure, never an eval surface) where earlier rounds had
one or two forms or asked a word out of context. Answers: Gemma-4-31B and DeepSeek-V3.2 (OpenRouter, ~$0.1), Sarvam-M
(cluster, round 4; rounds 5-6 queued at the time of writing).
- **Round 4**: decimal amounts (round 1 had ₹99.50 only), amounts under a rupee, decimal scaled amounts (₹3.5 lakh,
  ₹1.25 crore ...), plain and 24-hour clock times with odd minutes.
- **Round 5**: scaled amounts with two written decimals (₹9.70 lakh, ₹1.75 lakh, ₹13.25 crore).
- **Round 6**: phone numbers with a country code ('+' had been asked only as 'the word for plus').

Changes, all language-neutral:
- **Number slots match close spellings** (each word one edit apart, or fused: தொண்ணூற்றொன்பது for தொண்ணூற்று
  ஒன்பது), and a string filling two slots (22:10: hour ten, minutes ten) takes a slot of a value not yet said; a
  template must say an amount's rupees (₹17,141.50 had been read as its paise alone); amounts under a rupee are their
  own condition.
- **Scaled decimal amounts**: the family most readings take (keep the written scale word / say the whole number)
  decides, per written decimal count. Hindi keeps it (one decimal 17 : 11, two 16 : 8), Tamil keeps two (13 : 5) and
  is split on one (10 : 12), Telugu keeps, Kannada is split. Two written decimals are read as written (the zero of
  9.70 kept), digit by digit or as a number as the two-decimal answers do (Hindi, Tamil, Telugu digits; Kannada a
  number); a tie goes to the reading as written (the questions ask to say every value the form shows).
- **A template's last word, when it is the clock word or the date noun, is said unless the reply writes it next**
  (7:50 மணிக்கு, Dec 12 தேதிக்குள்), as the currency word already was.
- **The hour one before the clock word** takes the language's attributive one (the first word of its 'one lakh')
  where the hour-one readings do (Tamil ஒரு மணி 2 : 1; Telugu ఒక గంట 3 : 2 once Sarvam's round 4 came in).
- **24-hour times** keep the written number unless the 24-hour readings clearly convert (1.5 x); a class with no
  decision had fallen back to the am / pm template ('14 గంటల' became సాయంత్రం రెండు గంటలు).
- **'+' before a country code** is learned in context: Tamil பிளஸ் (the general question gave the arithmetic கூட்டல்).
- **Combining forms count only number words as 'more words'**: amount answers ('... லட்சம் ரூபாய்') had flipped
  Tamil's லட்சத்து back to லட்சம்.
- **Case endings glued to numbers join as the language's real text writes them** (`joins.py`, the generated
  language's tidy hook): 336491ஐ had been said ஒன்றுஐ, a form Tamil never writes (and the strict scorer's digit mode
  rejects). For each ending the real text glues after digits (2026ல, 336491-ஐ; >= 5 times), the text's own words that
  start like a number word and end with that ending give the join; an ending's vowel may appear as its vowel sign
  (Unicode names the pair). A join is kept when >= 2 number words with the same ending show it; it cuts only vowel
  signs and dead consonants, the joined word starts more like its own number word than any other (no 13th -> 23rd),
  the simplest attested join wins (நான்கை, not நான்கரை 4.5), and a form the text itself writes is never rewritten.
  Tamil: 217 joins from 35 rules (ஒன்றை, ஆறை, பூஜ்ஜியத்தை, ஐந்தாம், நான்காவது, ஆயிரத்துக்கும்); Hindi, Telugu,
  Kannada: none (no evidence, or no text).

| dev-R strict facts | rounds 2-3 | rounds 4-6 |
|---|---|---|
| Hindi | 93.9 | **95.4** (money 84.5 -> 91.8) |
| Tamil | 85.2 | **86.2** (phones 85.9 -> 94.5, IDs 91.1 -> 94.9, money 85.3 -> 83.3) |

| validation strict facts, read once per round (hand rules 97.9 / 96.2) | round 1 | rounds 2-3 | rounds 4-6 |
|---|---|---|---|
| Hindi | 95.8 | 95.8 | **96.3** (money 95.0, dates / times 95.0) |
| Tamil | 83.6 | 87.6 | **89.4** (phones 98.0, IDs 96.3, money 91.1, dates / times 83.7, ranges 65.0) |

The rounds 4-6 numbers (dev-R and validation) are of the last build: the joins and the combining-change guard below,
and Sarvam's answers to rounds 4-6 (Hindi two-decimal scaled amounts then split 18 : 15 and fall to the whole number).
Dev-R: Hindi 95.4, Tamil 86.2. The dev-R gains carried to validation; Tamil ranges stayed at 65.0 through every round
(dev-R 93.3), not examined (validation is read, not tuned on).

Telugu held-out (value kept & clean): times 96 (93 in round 1; rounds 1-17: 97), amounts 93 (87; 99). Held-out designed
forms: 100 / 100 / 100 for all four languages. Number core (test 2): Hindi 97.7, Tamil 74.6.
- **A learned combining change applies only to an ending the word has**: Telugu's thousand change (వేలు -> వేల) had cut
  వెయ్యి, a form of its own, to వెయ్య (1,299 read వెయ్య రెండు వందల ...); Telugu held-out amounts 87 -> 93.

Where the answers and the dev-R gold disagree (left to the answers, reported here):
- Two-decimal scaled amounts: before Sarvam's answers the Hindi answers kept the scale (तीन दशमलव दो पाँच लाख, 16 : 8),
  which the gold and the native note forbid (5 Hindi facts); with them the family splits (18 : 15) and the whole number
  is said (तीन लाख पच्चीस हज़ार). Tamil, Telugu and Kannada still keep the scale.
- Tamil dates with a year: the answers say the month and the bare day (ஏப்ரல் நான்கு இரண்டாயிரத்து ...); the gold
  wants the day form (ஏப்ரல் நான்காம் தேதி ...) or day first.
- Tamil one-decimal scaled amounts: split (12 expanded : 10 kept); the gold wants the half forms (இரண்டரை லட்சம்),
  which the answers give only some of the time (about 16 half to 9 point readings in scaled contexts, 14 : 16 bare).
- The Telugu reference-free check does not parse the attributive ఒక as one (its 'unseen' times show 92 for that).

## After rounds 4-6: real-text range check (29 Nov, no new questions, validation not re-read)

Tamil ranges stayed at 65 on validation in every round while dev-R read 93, so dev-R likely lacks some range shapes.
Without opening validation (or reading the hand rules), range-like spans of the Tamil real text (gemma_v1 train) were
rendered with the generated Tamil and read for reference-free faults:
- **The range closer was said twice** when the reply writes it ('... 14.08.2011 வரை' -> 'வரை வரை'): the closer is now
  said unless the reply's next word already is it (வரை, வரைக்கும்).
- **A month both ends share, in a month-first language**: '10-12 Nov' read 'பத்து முதல் நவம்பர் பன்னிரண்டாம் தேதி
  வரை' (the first end bare, the month moved to the second). The range answers that depart from the written order put
  the month once, first (நவம்பர் பத்து முதல் பன்னிரண்டு வரை; Tamil 4 readings, Kannada 3, from >= 2 models): with
  >= 3 such readings from >= 2 models the month is said once before the first day.
Dev-R unchanged (it has none of these shapes): Hindi 95.4, Tamil 86.2; held-out forms 100 / 100 / 100 for all four.

Real-text audit (`realtext.py`, reference-free): the 400 most frequent date / time / money / range / code shapes of the
Tamil and Hindi real text, each rendered as one span by the generated language: 0 flagged for a digit left, an English
fallback, a word said twice (digit words aside) or nothing said (Tamil 202 dates / times, 126 money, 60 codes, 12 ranges;
Hindi 181 / 126 / 81 / 12), after the two range fixes above.

Spot-checking Kannada and Telugu (no gold) found a value error: Kannada '$200' was read 'ಎರಡು ನೂರು ರೂಪಾಯಿಗಳು'
(rupees). Its foreign-currency class was undecided, and the whole-amount template, which spells the rupee word as a
literal, caught the dollar amount. Now an undecided foreign class takes the number and the currency's own word
(value-preserving; ಡಾಲರ್‌ಗಳು), a currency without a word is read in English and never falls to a rupee template, and
a trailing rupee literal is left out when the reply writes the rupee word next. The held-out check gained foreign
amounts and a 'currency kept' rate (rupees for ₹, never for $ € £): 100% for hi, ta, te, kn.

The same spot-check found Telugu scaled amounts without their rupees ('₹3.5 lakh' -> మూడున్నర లక్ష). Telugu answers say
the scale in its combining form before the currency word (మూడున్నర లక్షల రూపాయలు, మూడు కోట్ల రూపాయలు), which the
scale slot did not match, so the votes split over lakh- and crore-specific literals. The core's learned combining form
of a scale is now a slot of its own ({SCC}): Telugu reads మూడున్నర లక్షల రూపాయలు, పదిహేను లక్షల రూపాయలు. The held-out
check gained scaled rupee amounts (currency kept 100% for hi, ta, te, kn); dev-R and Telugu held-out unchanged.

Telugu answers say a whole amount's last group in its combining form before the currency word (నలభై ఐదు వేల రూపాయలు,
ఐదు వందల రూపాయలు, రెండు వందల డాలర్లు), while the core's 'followed' mode was learned before a scale word only (100
crore). The core gained `cardinal(n, comb_last=True)`, a slot for it ({NC}, folded into {N} for the template vote), and
a flag decided only on the forms where the two differ (Telugu 18 : 6 -> on; Tamil 0 : 13, Kannada 0 : 6 -> off). Checks
unchanged (held-out 100%, Telugu held-out amounts 93, dev-R Hindi 95.4 / Tamil 86.2).

**Validation, read once for this batch (round 7: the real-text range fixes, currency, the scale combining slot, the
last group combining before the currency word): Tamil 89.4 -> 91.1 (ranges 65.0 -> 79.6), Hindi 96.3 (unchanged);
hand rules 97.9 / 96.2.** The range fixes came from the real-text audit, not from validation, and carried to it.

## Rounds 8-9 (29 Nov): lone days and endings on codes

- **Round 8, lone days.** Round 3's '22nd', 'the 3rd', '12th' were answered with English ordinals in the script (the
  question allows English words); the native reading showed only in samples. Eight seeded lone days were asked again
  with the language's words asked for (as round 3 asked for the part of the day), the form left to the answers: Hindi
  पाँच तारीख (cardinal + date noun, 9 votes), Tamil ஐந்தாம் தேதி (day form + date noun), Telugu ఐదవ, Kannada ಐದನೇ.
  The template applies to a lone day written as an ordinal, the shape the answers read; a bare number keeps the
  cardinal ('10 மணிக்கு' is an hour: the first build said பத்தாம் தேதி மணிக்கு).
- **Round 9, endings glued to codes.** Only where the real text glues endings to long digit strings (Tamil: ல, க்கு, ஐ,
  இன்; Hindi, Telugu: none), codes ending in each digit were asked with each such ending (40 forms). The answers say the
  ending apart after the digit word (ஒன்று ஐ, பூஜ்ஜியம் ல; joined only பூஜ்ஜியத்திற்கு): the tidy hook now says that for
  the digit words, where the real-text joins had given ஒன்றை. Ordinary words of the real text were tried as join
  evidence and dropped: verb forms (செய்து -> செய்திருக்கும்) made joins no number takes.
- A generated helper's regular expression had lost its `\b` to the template's string escapes (a backspace in the file);
  the generated modules are now checked for control characters.

dev-R: Hindi 95.4 -> 96.2 (dates / times 93.6 -> 95.9), Tamil 86.2 -> 86.9 (IDs 94.9 -> 97.0). Held-out designed forms
100% on every check for hi, ta, te, kn; Telugu held-out unchanged (amounts 93, times 96). Validation not read for these
rounds yet.

## Round 10 (29 Nov): marks before a value; date nouns written in another script

- **Marks.** '>', '<', '~', '±' before a value had no question, and the generated languages dropped them (>₹50,000 said
  as ₹50,000, a different meaning). Two forms per mark (amounts, percentages, measures); `marks.py` finds the value's
  reading in each answer, steps over its unit or currency word, and decides the words before and after apart. A phrase
  counts when >= 2 forms with different values show it (Telugu and Kannada had said 'percent' in English after the
  ±2% value, which is not the mark's word); a tie goes to the phrase the real text uses more. Hindi से कम, से अधिक,
  लगभग, प्लस माइनस; Tamil குறைவாக, மேல், சுமார், பிளஸ் மைனஸ்; Telugu కంటే తక్కువ, కంటే ఎక్కువ, సుమారు, ప్లస్ లేదా
  మైనస్; Kannada ಕಡಿಮೆ, ಹೆಚ್ಚು, ಪ್ಲಸ್ ಮೈನಸ್ (its 'about' undecided: English 'about'). An undecided mark is said in English,
  never dropped. The held-out check gained 'mark kept' (4/4 for hi, ta, te, kn).
- **A date noun written in another script** ('8-10 tareekh') is said as the language's own word (तारीख); one in the
  language's script keeps its written form and ending (तारीखों, தேதிக்குள்).

dev-R after rounds 8-10: Hindi 96.5 (95.4 before round 8; hand rules 97.1), Tamil 87.0 (86.2; hand 90.5). Held-out designed
forms 100% on every check; real-text audit 0 flagged of 400 shapes (ta, hi).

**Dates written with an ordinal** (20th Jul 2025) are a shape of their own (`dmo_ord`, `dmoy_ord`), learned from the
forms written that way (rounds 2-3: 15th November, Feb 28th, 2026 ...): Tamil says the day form there (24 readings to 1
with the cardinal; ஜூலை இருபதாம் தேதி), while its plain dates keep the decided month + cardinal. An undecided
`dmoy_ord` takes the decided `dmo_ord` and the year, as plain dates do. When the reply writes the date noun right after a
day and month (Dec 12 தேதிக்குள்), the day takes its form before the noun, as the answers put it (Tamil, Telugu).
dev-R: Tamil 87.3 (dates / times 80.5), Hindi 96.5; held-out checks 100%; real-text audit 0 flagged.

**Validation, read once for rounds 8-10** (with Sarvam's answers to rounds 8-10 merged): Tamil 91.1 -> 91.2 (dates /
times 83.7 -> 84.2), Hindi 96.3 (unchanged; hand rules 97.9 / 96.2). Hindi's dev-R gain (95.4 -> 96.5) came mostly from
lone days written as ordinals ('5th ko'), a shape validation holds little of. dev-R: Hindi 96.5, Tamil 87.3; held-out
designed forms 100% on every check for hi, ta, te, kn.

## Round 11 (30 Nov): no new questions; what the reply writes is kept, and two pooling rules

A dev-R comparison of generated Tamil with the hand rules (91.8 on dev-R, 87.3 generated) found five general faults, none
specific to a language:
- **The reply's clock word inside the span** (7:15 மணிக்கு, a duration 4:30 மணி நேரம்) was replaced by the template's bare
  clock word or dropped, losing its ending. It is now said as written, as one written after the span already was
  (`lg_clock_written`): it takes the place of the clock word the reading ends with, else follows the reading.
- **A unit written in the language's script** (7-9 மணிக்குள்ள, a range of hours with the clock word as its unit) is said as
  written with its ending, as round 10 did for date nouns; a unit in another script still takes the language's word,
  and a symbol (%) is not a written word.
- **A bare number before the clock word** (1 மணிக்கு) is an hour and takes the decided hour form (ஒரு மணி, where the
  hour-one answers chose the attributive one: Tamil, Telugu), not the plain cardinal.
- **Endings on digit words** (round 9): a digit word said in any spelling the number questions give it (பூஜ்யம் ல
  counts for பூஜ்ஜியம்: a reading of 0 with support >= 2), as spellings pool elsewhere; a reading that drops the
  ending (the bare digit word) says less than the form and no longer competes. Tamil zero, four, seven and nine + ல are
  now decided, all said apart, as the other digits were.
- **Numbers in product / model names** (ID.model, from the planner since 29 Nov) were read digit by digit in the
  language (iPhone ஒன்று ஐந்து); no question has asked them, so they are a declared gap read in English.

The scorer (`eval/scoring/text.py`) gained two spellings it lacked: the formal dative on Tamil digit words
(பூஜ்ஜியத்திற்கு, which the round 9 answers give, beside the spoken பூஜ்ஜியத்துக்கு) and Hindi उन्यासी for उनासी (79). The
hand-written system's outputs and verdicts are unchanged on dev-R and validation. Re-emitting also showed that the
joins depended on the order the models were listed in (a '...டும்' -> ordinal join); the committed files are now the
default order's.

| strict facts | dev-R round 10 | dev-R round 11 | validation round 10 | **validation round 11 (read once)** | hand rules (validation) |
|---|---|---|---|---|---|
| Hindi generated | 96.5 | 96.8 | 96.3 | **96.3** | 97.9 |
| Tamil generated | 87.3 | 88.8 | 91.2 | **92.3** | 96.2 |

dev-R Tamil: 17 won, 0 lost (IDs and phones 12, ranges 3, hours 2). Held-out designed forms 100% on every check for hi,
ta, te, kn; the real-text audit flags 0; Telugu real text unchanged (held-out amounts 93, times 96). What remains on
Tamil dev-R is mostly the documented disagreements with the gold (scaled amounts, dates with a year, the part of the day
after the hour where the answers put it there) and durations, which no question has asked yet.

## Round 12 (30 Nov): split decisions asked again; durations; numbers in names

Asked on the cluster only (Sarvam-M, Gemma-4-E4B, Qwen3.8-27B; from round 12 on no OpenRouter model answers, the user's
call): 60 forms per language, seeded, and skipped where a drawn surface occurs in any eval text (`ask.SKIP12`).
- **B, decisions the answers split on** (chosen by each language's own vote margins, never by a gold): 7 one-decimal and 6
  two-decimal scaled amounts, 8 24-hour times without and 8 with the part-of-day nudge, 3 dates with a year in both
  written orders, 4 ordinal dates. They feed the existing learners (`shapes.later_forms`, prefix CB).
- **D, durations written like a clock** (3:45 hrs), which no round had asked: `round12.durations` learns a template per
  minute class over H / M / Q. A duration must be said with the language's hour word (round 1's `unit.hour`): Hindi
  answers had read '4:40 hrs' as the clock time चार बजकर चालीस मिनट (39 of 77 readings), a template that does not carry
  the meaning. Decided: Hindi {H} घंटे {M} मिनट, Telugu {H} గంటల {M} నిమిషాలు, Kannada {H} ಗಂಟೆ {M} ನಿಮಿಷಗಳು, Tamil per
  minute class ({H} {M} மணி நேரம் at :30, {H} மணி {M} நிமிடங்கள் at :45, {H} மணி நேரம் {M} நிமிடங்கள் otherwise).
  A clock word that spells the hour unit with the next word (4:30 மணி நேரம், மணி நேரத்தில்) is read as a duration, and
  a word the reply writes next is not said twice. Whole hours (4:00 hrs) were not asked and stay English.
- **M, numbers in names** (Pixel 7, Boeing 787, Augmentin 625, Nokia 1100): `round12.names` classes each reading's number
  as the language's words (whole, pairs, digits) or English; the language's words need 1.5 times the English readings.
  English in all four languages (Hindi long numbers 30 : 26, short 20 : 49; Tamil 24 : 43 and 33 : 46), so ID.model
  is now decided rather than a declared gap.

The emit is now the same in every process (`joins.learn` iterated a set and broke ties by counting order; a tie now goes
to the form the real text writes as it is), and joins are also learned for the last word of decided templates.

| strict facts | dev-R round 11 | dev-R round 12 | validation round 11 | **validation round 12 (read once)** | hand rules (validation) |
|---|---|---|---|---|---|
| Hindi generated | 96.8 | 96.8 | 96.3 | **96.5** | 97.9 |
| Tamil generated | 88.8 | 89.5 | 92.3 | **92.3** | 96.2 |

dev-R Tamil: 7 won, 0 lost, all times (the re-asked 24-hour forms put the night and morning words before the hour:
இரவு எட்டு மணிக்கு, where the ending now lands on மணி). Validation Hindi dates / times 95.0 -> 95.8. Held-out designed
forms 100% on every check for hi, ta, te, kn; real-text audit 0 flagged; Telugu real text unchanged (held-out amounts
93, times 96). Known: where a Tamil template now ends in நிமிடம் and the reply glues an ending to the span, the ending
stays unjoined (நிமிடம்க்கு); the joins cannot tell நிமிடம் from நிமிடங்கள் in the real text.

## Borrowing from related languages (30 Nov)

A structural decision a language's own answers split on can take a prior from the same decision in its relatives
(`borrow.py`; rules fixed before any measurement):
- Structural decisions: the part of the day before or after the hour (per part), 24-hour times kept or converted, a
  scaled amount's scale word kept or the whole number said (one / two decimals), the attributive hour one, the
  combining number before the currency word, numbers in names in the language's words or English.
- A language's own decision stands when its own counts are decided by the study's margin (>= 2 and 1.5 times the
  runner-up). Otherwise its counts take a prior worth ALPHA = 4 votes: the relatives' own vote shares where they decide
  that decision, weighted by relatedness; the pooled counts must clear the same margin, else the own rule stands.
- Relatives: the same top-level family (`spec.Lang.family`, Glottolog metadata: Hindi Indo-European; Tamil, Telugu,
  Kannada Dravidian), never a rule. Weight: how often the two languages' own decided decisions agree, (agree + 1) /
  (both + 2). Relatives lend only their own counts (pass 1), so nothing circulates. `emit --lang all` builds in two
  passes and writes `own_decisions.json` and `borrowed.json`.

**On the four languages with all answers it changes nothing.** Tamil's split decisions are well attested and genuinely
divided (scaled one-decimal 10 kept : 13 expanded, morning 8 : 8, evening 7 : 5): a prior of 4 votes does not move
them past the margin. Kannada's one split (afternoon 3 : 3) borrows 'before' from Tamil and Telugu, its own tie-break.
Hindi has no relative among the four. The generated files are byte-identical to round 12's. The decision similarities
(below) put Tamil nearest Kannada and Telugu and farthest from Hindi, but Hindi–Kannada is also 0.80: on about ten shared
decisions the data alone is a noisy guide to the family, which is why the family decides who may lend.

| similarity | hi | ta | te | kn |
|---|---|---|---|---|
| hi | – | 0.50 | 0.67 | 0.80 |
| ta | 0.50 | – | 0.80 | 0.88 |
| te | 0.67 | 0.80 | – | 0.82 |
| kn | 0.80 | 0.88 | 0.82 | – |

**Where the evidence is thin it helps** (`borrow_eval.py`, fixed before running, no gold): each Dravidian language's
decisions from ONE cluster model's answers, without and with borrowing from its relatives (built from all answers),
against the language's decisions from all cluster answers, on the decisions those decide:

| one model's answers | own only | with borrowing |
|---|---|---|
| Tamil | 22 / 27 | 23 / 27 |
| Telugu | 21 / 33 | 26 / 33 |
| Kannada | 19 / 27 | 23 / 27 |
| all | 62 / 87 (71%) | **72 / 87 (83%)** |

Of the 13 decisions borrowing changed, 11 moved to the all-answer decision; one moved away (Tamil morning from
Sarvam's answers alone) and one went from undecided to a wrong one (Tamil one-decimal amounts from Gemma's). Most gains
are decisions one model's answers say nothing about (0 : 0), which the relatives fill in instead of a default. This is
the setting of a new language asked fewer questions or answered by fewer models; a new language of a family with no
built relative (Bengali, Marathi next to Hindi) would be the next test.

## Round 13 (30 Nov): the planner's and the text code's words, and what the emitter writes from them

Source: `docs/plans/rules_decoupling.md` section 5. Built offline (nothing asked yet: no answers, no model call); the questions, the
learner, the emitter step and the checks are tested on a made-up language. Round 13 is 229 questions per language, each also at 3
samples at T = 0.8. (This work was first numbered rounds 11 and 12; Member C's rounds 11 and 12 were merged first and keep those numbers.
The designed duration forms were dropped from round 13: round 12 already asks durations written like a clock, and `duration_style` reads its `CD` answers.)

| format | n | what is asked | answer | decided by |
|---|---|---|---|---|
| `KB` | 63 | 44 families, 488 English seed words in batches of at most 12 (`seeds.py`): planner cue families (address, bank, medical, train, run, ledger, product, count noun, label word, district noun, document noun, institution, steps, medicine, minimum noun, money word, unit after a number, clock word, number word), time cues, head-count nouns, total words, ID cues, duration cues (words and 3 designed sentences), hour and minute words (one word, two words, forms with endings), range closers, words that make `h:mm hrs` a clock, endings meaning at / within, and the lexicons hi and ta have that te and kn lacked (approximately, blood pressure, distance, ordinal suffix, number label, spelled small numbers, per, per year, year words, financial year, between / during, glued range joiner) | `{"items": {"<seed>": {"script": [...], "latin": [...]}}}` | a form needs 2 models (greedy answer, or 2 of 3 samples), no digit, 80 percent in the script; a form with a space only in a phrase family |
| `KL` | 6 | the 60 most frequent function words of six kinds (postpositions, particles, pronouns, auxiliaries, conjunctions, question words) | `{"words": [...], "continuers": [...]}` | 2 models and 20 occurrences in the language's real text, 3 models where there is no text; continuers need 2 models |
| `LN` | 26 | how a speaker names each letter when reading a code | `{"answer": ..}` | 2 votes and twice the runner-up; a letter left undecided keeps the code in English |
| `L` | 124 | spoken titles and their dotted short forms (8 + 8), symbols alone between words (8), 40 units singular and plural, 20 more currencies | `{"answer": ..}` | 2 votes and twice the runner-up |
| `W` | 5 | 50 everyday meanings: the full word in script and the short Latin chat spellings | as `KB` | a spelling needs 3 models; `always` unless it is a word of en / hi / ta, else `cue_or_num` |
| `C` | 5 (items `CK000`..) | code forms: `OTP 5512`, `PNR 4521093`, `MH12 AB 1234`, `AB12`, `*121#` | `{"spoken": ..}` | the digit words are used in at least half of the readings (`reads_codes`); USSD stays English unless 3 models answer natively |

Seeds are English general vocabulary written in `seeds.py`, never an eval, dev-R or training row. A KB / KL / W answer is read by
`cue_answers.py`; LN, L and C answers (and round 12's `CD` duration answers) are read by `answers.load` like the earlier rounds.

**Collisions.** A cue row that is a row of another language's cue lexicon (a different family), a common English word, a function word of
any language, or one of the language's own function words is listed in `learned["report"]["collisions"]` and not written. A row the base
rule book already has for the same lexicon is `redundant` (counted, not written). Forms dropped for a digit, the wrong script or a space
are in `report["invalid"]`.

**What the emitter writes** (`emit.emit_cues`, called by `emit.build` when KB answers exist; `--no-cues` skips it; `learned = cues.learn(...)`
is the dict of section 5.3 of the plan):

| file | content |
|---|---|
| `rules/<code>/planner.star` | every `cue_*` lexicon of the planner, `cue_function_extra`, `duration_hour` (a phrase row names the language), `duration_minute` (stems of forms with endings), `after_unit_stop`, `ending_at_cs`, `ending_within_cs` (stems), `hours_word_cs`; `language(terms = {"minute_word": ..}, duration_style = ..)` |
| `rules/<code>/words.star` | `range_closed_by` and the lexicons hi and ta fill that te and kn lacked (`approx_word`, `bp_word`, `distance_word`, `ordinal_suffix`, `number_word`, `word_number`, `per_word`, `per_period`, `year_word_before/after`, `fy_word`, `range_mid`, `range_joiner_glued`, `hour_after`) |
| `rules/<code>/text.star` | `sentence_continuer`, `glued_ending`; `language(translit, sentence_marks, letter_names, symbols, reads_codes)` |
| `rules/<code>/tables.star` | `table("part_word" / "day_parts" / "marks" / "joins", ..)` from the rounds 1-10 data (`functions_data`) |
| `rules/<code>/codes.star` | the code reader (`say_named_code`: digit words, letter names, `+`); the language.star of a build with round 13 has no `reader("code")` |
| `frontend/data/lang/<code>/*.tsv` | the data overlay (`short_forms`, `function_words`, `name_titles`, `measure_units`, `currencies`); read by `tables.rows`, `short_forms.load`, `planner/cues.never_name`. `RIME_LANG_DATA=<dir>` points the overlay somewhere else |

Every learned row is on its own line with a comment (`# r13: 4 votes (models); seed: ..`); a data row has the same comment on the line
above it. `translit` (needs a transliterator model) and `sentence_marks` (the script's full stop) are written but not learned.

**Generated data is json for hi, ta, te and kn.** `generated/<code>_core.json` (the number tables `T`) and `<code>_functions.json` (`WORDS`, `PARTS`, `JOINS`,
`MARKS` ..) hold the language data; the `.py` files next to them are 12 and 17 lines that read it (`frontend/questionnaire/langdata.py`
keeps tuples and int keys). bn, gu and ml were not migrated: their `generated/<code>_core.py` and `_functions.py` (331 to 368 lines each) still inline the data. The golden probe digests of `frontend/questionnaire/tests/langlib_golden.json` were unchanged by the factoring; they changed once, when round 11 and 12's regenerated data and helpers (`lg_unless_written`, `lg_hour_unit`, `lg_clock_written`, `lg_unit(written=)`, now in `langlib.py`) were merged in.

**Checks.**
- `python -m eval.experiments.questionnaire.langgen.cue_check --langs hi,ta,te,kn`: rows per lexicon, per `language()` key and per
  `table()` for each language (from `outputs/questionnaire/langgen/rules_<code>` when it exists, else the hand rule book); exit 1 when a
  lexicon that hi and ta both fill is empty for te or kn; for hi and ta with a generated root, the recall of the hand list.
- `RIME_RENDERER_RULES=outputs/questionnaire/langgen/rules_kn python -m eval.experiments.questionnaire.langgen.cue_probes --lang kn`:
  designed replies built from the language's own rows, a positive and a negative per planner decision (D13 debit / drive / district /
  minimum / minutes, D12, D7 with hour word, cue, stop word, clock word, at / within endings and the two-word form, D17, D18, D16) and one
  probe per moved reader (code letter names, continuers, glued endings, hours word, tables, symbols, titles, units, currencies, short
  forms). A probe whose lexicon has no row is `missing`; any `missing` or `FAIL` exits 1.
- Fixture: `frontend/questionnaire/tests/fixtures/xx_fixture.py` writes synthetic answers of five models for a made-up language `xx` (nonsense
  in Kannada letters, marked as a test fixture), including the cases the thresholds must get right, and builds a rules root and overlay;
  `frontend/questionnaire/tests/test_cues_emit.py` runs it end to end in both duration styles (the fixture writes round 12's `CD` answers).

Not done: asking the questions (no answer source decided), regenerating te and kn from answers, native review of the answer-only rows.

## One questionnaire pipeline: the dynamic rounds move into langgen (30 Nov)

**Why there were two pipelines.** The first study (`eval/experiments/questionnaire/`, 27-28 Nov) built Hindi and
Tamil rule packs for the regex renderer (since removed), then Telugu through round-specific scripts (`telugu_*.py`).
Its follow-up questions were dynamic: the compiled rules' failures chose them (`telugu.round4`, `telugu_classes`,
`telugu_gaps.py`, `gaps.py`) and the agentic loop (`loop.py`) ran that without a person. langgen (29 Nov) rewrote the
idea once for every language and for the span renderer, with language-neutral evidence rules, but its rounds 1-12 were
designed by a person after reading each round. From 30 Nov langgen is the one pipeline: the first study's question
selection is ported into it (`followup.py`), and the first study's code stays only as the record of how the shipped
Telugu rules and the Hindi / Tamil written words (`rules/<hi|ta>/questionnaire.star`) were made (not changed).

| first study | what it did | in langgen |
|---|---|---|
| residual (`loop.py`, `telugu.round4`) | forms the rules read wrongly become questions | `followup.residual`: the asked half of real text, read with a fault (digit, English hand-off, repeat, empty, value not said) |
| exception, audit (`loop.py`) | thin rules and covered forms asked again | `followup` split (decisions the answers split on) and audit (the thinnest decided conditions) |
| gap words (`gaps.py`, `telugu_gaps.py`) | words a span leaves unread, asked what they are | `followup` word trigger; decided words join the written lexicon |
| one model approving its own answers | carried that model's conventions into the rules (runs 4-5) | several models vote on every question; langgen's evidence rules decide |
| held-out half of real text (`telugu.py`) | never asked, the reference-free check | `followup.held_out`, by a hash of the surface |
| retry, choice, agent proposals (`loop.py`) | answers that disagree with their samples; two readings of one form; forms the model proposes | not ported (samples already vote; no second recogniser; proposals left for later) |

A round: `followup --lang <code> --round <R>` writes `inputs/lg_dyn<R>_<code>.jsonl` from the current build (run with
the language's `RIME_RENDERER_RULES`); the models answer it on the cluster; `merge_in`; `emit --lang all`. The rounds
stop when no trigger yields a question.

### The dynamic rounds A-E (30 Nov): results

Every question chosen by `followup.py` from the current build; answers from the cluster models only (Sarvam-M,
Gemma-4-E4B, Qwen3.8-27B; debug and high queues); `emit --lang all` after each round.

| round | Hindi | Tamil | Telugu | Kannada | what it found |
|---|---|---|---|---|---|
| A | 23 | 22 | 13 | 25 | residual (2020 – 2021, 15:50 hrs, 1:25PM), splits (24-hour keep / convert, scaled amounts, part of day), audits |
| B | 30 | 27 | 10 | 18 | word trigger: Hindi bajhe, baj, rupya, rupess; Tamil's 'clock words' naal (day), நிமிஷம் (minute) rejected |
| C | 14 | 18 | 2 | – | Hindi bje and five more rupee spellings; Tamil maniku, clock, laks, கோடியும் |
| D | – | 15 | – | – | Tamil rps, rupa, கோடிக்கு, கோடியே |
| E | – | 5 | – | – | Tamil லட்சத்தில் |
| F | stop | stop | stop | stop | no trigger yields a question |

Rules added on the way (all general): a written-word decision must agree with the real text's tags (a clock word is
tagged a time in most of its spans, a rupee word money; the models had answered naal 'day' as a clock word, tagged a
measure 62 times); words any lexicon of the rule book already reads are not asked; a split decision is asked in at most
two dynamic rounds (then it is genuinely divided and keeps its value-preserving default); an audit is for a decided
condition with fewer than 10 votes and is done once; the value check accepts the 24-hour hour and the attributive one.

The Hindi written lexicon found by the loop (clock: baj, bajhe, bje; rupees: rupayes, rupess, rupey, ruppes, rupya,
rupye, रूपए) is the list the first study's round 18 found for the hand-written rules, found again with no person.

| | round 12 (designed) | after the dynamic rounds |
|---|---|---|
| dev-R strict facts, Hindi / Tamil | 96.8 / 89.5 | 96.9 / 89.5 (one fact won each, none lost) |
| validation strict facts (read once), Hindi / Tamil | 96.5 / 92.3 | 96.4 / 92.3 |
| held-out half of real text (never asked), forms flagged | – | Hindi 0 of 486, Tamil 0 of 267 |
| held-out designed forms, every check | 100% | 100% (hi, ta, te, kn) |

Validation Hindi changed by seven facts: won 8 bajhe (the new spelling), shaam 7 baje, 11pm; lost four night times
(raat 9 baje, raat 11 baje, 22:15, 21:30): the re-asked night forms moved the Hindi night word to रात के नौ बजे, where it
said नौ बजे रात; both are natural, the gold's strict reading has no के. An answer-against-gold wording difference, left
to the answers as before. GPU: about 1.2 h of the ledger's 20 for rounds 12 and A-E together.

## Three new languages: Bengali, Gujarati, Malayalam (30 Nov)

Run with no change to the method: the designed rounds' questions (rounds 1-6, 8, 10, 12; round 9 needs real text, which
these languages do not have here), then the dynamic rounds (split and audit only, for the same reason) until no trigger
yields a question: rounds A-C, round D empty for all three. Answers from the cluster models only (Sarvam-M,
Gemma-4-E4B, Qwen3.8-27B; high queue); built together with hi, ta, te, kn (`emit --lang all --langs ...`), so borrowing
could lend. Marathi was left out: it shares Devanagari with Hindi, and the renderer picks a language by script.

**One general rule was missing, found on Bengali:** Bengali says an hour with a classifier glued to it (চার + টা =
চারটা), so no time reading carried the hour slot and every Bengali time condition was undecided. `shapes.hour_suffix`
now learns such a suffix from the time readings of any language (the same short ending after the hour's cardinal for
>= 3 hours, from >= 2 models, in >= 20% of the readings): Bengali টা (142 readings, 12 hours, 3 models); no other
language qualifies, so their readings are unchanged.

| | Bengali | Gujarati | Malayalam |
|---|---|---|---|
| family / relatives built | Indo-European / Hindi | Indo-European / Hindi | Dravidian / ta, te, kn |
| dynamic rounds (questions) | A 16, B 11, C 3 | A 30, B 25, C 5 | A 17, B 14, C 1 |
| undecided after the rounds | none | none | foreign amounts (default) |
| held-out designed forms: digit / script / value / currency / mark | 100 / 100 / 100 / 100 / 4 of 4 | same | same |
| number core = a model's reading, 0-100 / large numbers | 98% / 86% | 98% / 81% | 100% / 72% |
| decision similarity, nearest | Gujarati 0.88 | Bengali 0.88 | Tamil 0.91 |

For comparison the number core matches a model's reading for Hindi 100 / 97%, Tamil 100 / 80%, Telugu 100 / 92%,
Kannada 100 / 86%. Malayalam's large numbers (72%) are the least settled part: its fused compounds are composed by the
core where no model said that exact compound. Borrowing changed nothing in the final builds: Bengali and Gujarati could
only borrow from Hindi, whose own decisions on their splits (24-hour times, part of day) are split too; Malayalam
borrowed its evening word position from Telugu and Kannada after the designed rounds, and its own answers settled it
in round B. The decision similarities, learned from the data alone, put Malayalam next to Tamil and Bengali next to
Gujarati; Hindi stands apart from all (0.5-0.6).

**The round trip is not a usable quality check with these readers** (`roundtrip.py`, a negative result). The cluster
models read each generated reading of the 78 held-out forms back to a written value. Calibrated on Hindi and Tamil,
the check cannot tell the gold-validated hand rules from the generated ones (values recovered by the majority: Hindi
hand 82%, generated 80%; Tamil hand 69%, generated 78%) and fails mostly on amounts, even for the hand rules (Hindi
money 50%): the readers mis-transcribe correct readings (आठ लाख इक्यासी हज़ार पाँच सौ अट्ठाईस रुपये, ₹8,81,528, came back
as ₹8,12,528, ₹8,12,588 and ₹8,21,528). The new languages' figures (Bengali 74%, Gujarati 65%, Malayalam 78%) are
therefore the readers' limits, not the readings'. A gold-free check needs a stronger reader or a native speaker; the
reference-free checks and the core consistency above are what can be said without one.

GPU: about 2.1 h of the ledger (16.4 of 20 used).

## Bhojpuri, a language sharing Hindi's script (1 Dec)

Run with the method unchanged (designed rounds, then dynamic rounds A 21, B 16, C empty; cluster models; high queue).
Marathi had been left out because the renderer picks a language by script; Bhojpuri is chosen instead by an explicit
pair hint (`bho`), tagged as hi-en and relabelled (`frontend/renderer/pipeline.py`), and read with
`frontend/renderer/rules/bho`, a folder outside the rule book's registry that only a bho-en reply sees
(`engine.reading`). After a rebuild, copy `outputs/questionnaire/langgen/rules_bho/bho/language.star` there.

    python -m eval.experiments.questionnaire.langgen.emit --lang all --langs hi,ta,te,kn,bn,gu,ml,bho
    RIME_RENDERER_RULES=$PWD/outputs/questionnaire/langgen/rules_bho \
        python -m eval.experiments.questionnaire.langgen.followup --lang bho --round C --no-render \
        --eval-file /path/to/bhojpuri-part-3/final.jsonl          # its gold kept out of the asked forms
    python -m eval.experiments.questionnaire.langgen.pair_eval --file /path/to/bhojpuri-part-3/final.jsonl \
        --pair bho-en --split validation

Bhojpuri showed two general gaps, fixed for every language (details and figures: RESULTS.md section 7):
- **The number core read a decade by its pattern even where the answers mostly fuse** (Qwen's चालीस दो against
  Sarvam's बयालीस turned the whole 40s into चालीस + unit; the same cause as Bengali 65 and Gujarati 47 on 30 Nov). A
  decade now reads the way most of its answers do, a reading must add up to its number, a number's spellings stay
  with it, and a number no answer says right is read as tens + unit.
- **Years in hundreds were not a known shape** (उन्नीस सौ अट्ठानवे, every Hindi and Bhojpuri answer for 1998 and
  1947): a {YH} slot and a decision per century; Hindi and Bhojpuri 1100-1999 now read that way.

Tried and dropped: pooling a template with the same template plus one trailing word (to drop round A's ... शाम को)
also pooled away words that belong to the reading (मिनट, నిమిషాలు, ನಿಮಿಷ, the foreign currency word); round B's
answers then settled the को themselves. Bhojpuri gold, validation: 68.8 strict facts (the Hindi rules read as
Bhojpuri 81.2, on Hindi-proxy readings); judged sample 80.0%.

## Results per language

All seven languages' figures in one place (gold accuracy for Hindi and Tamil, the Telugu real-text check, the
reference-free checks, number-core consistency, a judged sample of 30 forms per language with its calibration, the
round-trip negative result): [RESULTS.md](RESULTS.md); the judged readings: `judged_30nov.csv`.
