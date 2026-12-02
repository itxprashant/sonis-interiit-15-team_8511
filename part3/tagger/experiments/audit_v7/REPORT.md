# audit_v7 report (29 Nov): the final tagger B_s4, red team, and why Tamil is behind

Inputs and method: README. Validation, dev-R tune / hold and the hand-written 100 were scored against the v7 gold
(`audit.py`); validation's lost facts were split by cause with the bench's own per-span fields (`tag_ok`, `text_ok`,
`forbidden` in `joined.jsonl` of the plan_spans validation run); 90 code-built probes were run on the checkpoint (`probe.py`).
Test was not read. Raw outputs: `~/projects/cluster_pull/tagger_audit/{out,probe}` (outside the repo).

## 1. Headline: Tamil's lag is mostly not the tagger

Validation, final system (planner -> span renderer, B_s4 tags, e2e), strict text verdict:

| | hi-en | ta-en | ta-en losses: tag wrong | ta-en losses: tags right, reading wrong |
|---|---|---|---|---|
| facts | 96.7 | 93.5 | 13 | 47 |
| names | 93.4 | 83.9 | 11 (+27 EMAIL.person, see 3.2) | 11 |
| others | 89.2 | 88.9 | 58 | 42 |

Span F1 against the v7 gold (exact bounds + leaf):

| set | hi-en | ta-en |
|---|---|---|
| validation | 89.2 | 90.5 |
| dev-R tune | 94.8 | 93.7 |
| dev-R hold | 96.7 | 93.6 |
| hand-written 100 | 89.7 | 88.0 |

The tagger is 1-3 F1 behind in Tamil on dev-R, level on validation. The 3.2-point fact gap on validation is mostly
readings (47 of 60 losses), and about 20 of those 47 are valid Tamil readings the scorer rejects (3.1).

## 2. Tagger failure points (ranked by what a listener hears)

| # | failure | where | evidence | audible? |
|---|---|---|---|---|
| F1 | **number-span language is guessed in Tamil** | ta-en, both directions | validation: 51 en->ta + 44 ta->en (hi-en: 78 hi->en, 10 en->hi); tune 29 / 23 | yes: picks Tamil or English number words |
| F2 | **SHORT read as LETTERS / TITLE / NAME** (`T&C`, `LPA`, `YoY`, `P.O.`, `Syp.`, `Teh.`, `Encl.`, `Retd.`, `Lt. Col.`) | both | validation SHORT -> LETTERS 46 (ta 24, hi 22); ABBREVIATION is the largest tag-caused `others` loss (hi 18, ta 17) | yes: spelled out instead of expanded |
| F3 | unit / class confusions: `LPA` -> MONEY, `1900 hrs` / `18:10` -> MEASURE, `BP 130/85` -> LETTERS+SCORE, `₹2,000` -> SCORE, model names (`iPhone 15`, `Boeing 737-800`, `S24PLUS`) untagged | both | about 25 tag-caused audible losses per pair on validation | yes |
| F4 | **Tamil-script month left out of the date span** (`ஜூன் 13` -> only `13`) | ta-en | DATETIME too_short: val 25, tune 34, hold 11; probes: pure Tamil 1/5, `-ஆம் தேதி` 0/5, with a year 1/5. Cause: training labels split it in 60% of cases (sangraha 291/444, v7gen 34/41; Latin months 95% joined) | **no today** (3.3): the split even reads better |
| F5 | name + caste / family word (`செல்வம் கவுண்டர்`) cut to the first word | ta-en | NAME too_short val 17, tune 13; probe 3/4. 6 such names in all of train_v7, 35 in validation gold | no (the word is read as itself) |
| F6 | digit UPI handle `9876543210@ybl` -> PHONE | both | val EMAIL -> PHONE 12; probes 1/3 per pair; 0 digit handles in train_v7 | no (read digit by digit either way) |
| F7 | Tamil-script formal text (news: sangraha / naamapadam) | ta-en | span F1 70 vs 92 for code-mixed replies; untagged foreign names / models; `RM2`, `TL`, `JPY` | partly; rare in agent replies |
| F8 | a template family in Hindi (`स्टेशन कोड:SBC`, `08:10PM बजे`) | hi-en | 60 of hi-en's validation errors come from ~30 near-identical `comi_lid_test` rows | one family, not general |

What held up under the red team (all pass): Tamil case suffixes glued to numbers (`₹500க்கு`, `10மணிக்கு`, `5கிலோ`,
`Rs.500/-`), Tanglish times (`10 mani-ku`), Tamil and Devanagari digits, initials and honorifics, names with `-க்கு`,
phones in three formats, ordinals `Nவது` / `N-வது`, spans at the end of a 60-word reply and across the window cut, span
language in Tamil-script replies. Subword truncation is not a risk (Tamil 2.2 subwords per word, no eval row over 192).

## 3. Not the tagger, but where Tamil loses most

3.1 **Scorer folds for Tamil number words.** About 20 of the 47 tag-right fact losses are valid readings the scorer
rejects: `நாற்பத்தொன்றாயிரத்து` vs gold `நாற்பத்தொரு ஆயிரத்து`, `இருபத்தைந்தாயிரத்து` vs `இருபத்தையாயிரத்து`,
`ஏழு மணி பதினைந்து நிமிடத்துக்கு` (case suffix on the time) vs `...நிமிடம்`, year `இரண்டாயிரத்து இருபத்தேழு` vs `இருபத்தி ஏழு`,
date order. Hindi has one spelling per number; Tamil has sandhi variants the folds do not cover.

3.2 **EMAIL.person in Tamil replies.** The tagger marks `kavya.sharma@ybl` EMAIL with value `person` correctly; the renderer
reads the name part in Roman (`kavya dot sharma`), and the name check rejects it in a Tamil reply (27 of Tamil's 38
name losses; Hindi has a handful).

3.3 **Tamil date reading.** With the gold span (`ஜூன் 13-ஆம் தேதி` as one DATETIME) the renderer says `ஜூன் பதின்மூன்று தேதி`
(ordinal lost); `மார்ச் 11` becomes the cardinal `மார்ச் பதினொன்று`. B_s4's "wrong" split happens to give the better
`பதினொன்றாம் தேதி`. Fixing F4 in the tagger before the reader would make speech worse.

3.4 Other Tamil readings: `1:45 மணிக்கு` -> `ஒரு நாற்பத்தைந்து மணிக்கு`; foreign currencies (`TL`, `JPY`, `EUR`, `CNY`, `RM`);
Tamil ordinals in the normaliser (`21-வது`, `23ஆம்`: 17 `others` losses).

## 4. Plan

Order matters: readings before labels (3.3), measurement before tuning (3.1). Test stays sealed; every change is tuned on
dev-R tune and validated on dev-R hold + validation under a criterion written before the read, as in plan_spans.

**Stage 1: measure Tamil honestly (scorer, no system change; ~half a day).**
1. Tamil number-word fold table in the text scorer (sandhi variants of tens + thousand / lakh, `-க்கு` / `-ல` on time and
   date words, year forms). Built by code from the number grammar, each pair of variants confirmed by Gemma + Qwen blind
   (both must agree), spot-read by a Tamil speaker. Applied to both pairs; rescore validation and dev-R; report old and new.

**Stage 2: Tamil readings (renderer; 1-2 days). Biggest real gain.**
2. EMAIL.person in Tamil: read the person part through the name transliteration (Tamil script), domain and digits as now.
   Expected: validation Tamil names ~84 -> ~92.
3. Tamil DATETIME reader: a month + day span reads the day as `-ஆம் தேதி` ordinal; time `H:MM மணிக்கு` reads
   `H மணி MM நிமிடத்துக்கு`; carry the case suffix. Golden tests from the wrong cases above; add them to `docs/wrong_cases.md`.
4. Foreign currency names in Tamil and Tamil ordinal normaliser cases (`N-வது`, `Nஆம்`).

**Stage 3: tagger data repair + retrain (1 day + ~1 h GPU per seed).**
5. Decide the number-span language convention (F1; the open "rule 3" decision: rule 3 disagrees with 29-32% of synthetic
   training labels and 93 of 809 test-gold spans). Then apply it to train_v7 by code and check the eval gold follows it.
   This is the largest audible tagger lever in Tamil.
6. Deterministic label repairs in train_v7 (code, PS §9-safe): Tamil-script month next to a day -> one DATETIME (after 3);
   one convention for inflected `தேதி*` after a date (train joins 29 / splits 47; gold joins); name + caste / family word
   -> one NAME.
7. Coverage cells for the generator (`dataset_generation/data/final_v7/cells.py`; Gemma writes, Gemma + Qwen label):
   short forms in context (F2: the 46 confused forms and their families), `LPA` / `hrs` / `BP x/y` / product models
   (F3), digit UPI handles (F6), Tamil names with caste words (F5), a little Tamil-script formal register (F7). About
   1,500-3,000 rows; the same gates and judge as the 29 Nov generation.
8. Retrain B on the repaired data, seeds 4/5/6 (B_s4 config, 30k steps, ~55 min each). Promote only if, on dev-R hold +
   validation: ta-en span F1 +1.0 or more, no leaf with n >= 20 down more than 2, facts not lower in either pair, and
   the heard check holds.
9. Optional, after 8: a 3-seed ensemble (average emissions). Measure latency first; CPU inference is ~3x.

**Stage 4: guard rails.** Keep `probe.py` as a regression check (all families must pass after a retrain); add the F1-F6
probes that fail today as expected-fail cases.

Not proposed: more Hindi template rows (F8 is one family); MAX_LEN changes (no truncation seen).
