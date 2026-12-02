# scorer_audit

**Question.** An outside review reproduced the regex renderer scoring 82.2 % of facts on `eval/data/clean` `test` with gold tags
(hi-en 89.4, ta-en 73.6) and sorted the 154 misses into "scorer normalisation", "label convention", "renderer bugs" and "garbage
source". Is that right? How much of the gap is the scorer and the dataset, how much is the renderer, and can the fixes accept a wrong
value?

**Fairness rule (added after review).** The folds were found on one renderer's `test` misses, so they are split by how much judgement they
need. *Spelling folds* (the same words spelled two ways: Tamil sandhi, Hindi nukta/chandrabindu/numeral spellings) are the **headline**.
*Convention folds* (UPI handle spelled / run together, `a m` = `am`, RANGE connectors/units/month position) favour whichever frontend keeps
the source's `se` / `days`, so they are **off by default** (`text.CONVENTIONS = False`) and reported beside it. The wording-free *value* column is
the fair cross-check. Every rule was checked on `validation`, which it was not found on, and on non-fact spans (`others`), where it first regressed.

**Inputs.** `eval/data/clean/final.jsonl` (`test` and `validation`; every rule below was found on `test` misses and then checked on
`validation`, which it did not see). The regex frontend on gold tags with no models: `FAKE=1 SPLIT=<split> python -m eval.runner.bench
items | xlit decode | run regex decode`. The pre-audit scorer is read from git (`BASE`, default `f13a734`).

**Criterion.** A scorer change is kept only if all hold: (1) no fact that was right becomes wrong (`oracle` stays at 99.9 %, nothing
lost on either split); (2) `raw` stays at 0; (3) the wrong-fact control (fact A's readings against the spoken text of a different fact B of
the same class and language) does not accept more than before; (4) every fold has a positive and a negative test in `eval/tests/test_text.py`.
The value scorer is held to: the gold spoken text of a fact passes it.

**Run.** `pip install -e ".[eval]" && python eval/experiments/scorer_audit/audit.py` (about 2 minutes; writes `results.md` next to it).

**Result (2026-11-06).** See `results.md` for the numbers and the table below for what they mean.

| | claim in the review | what the audit found |
|---|---|---|
| headline | 82.2 % facts (test) | reproduced exactly: 154 misses of 865 |
| "port PR #5, ~7 points" | PR #5 is scorer work | PR #5 changes the *value* scorer (`fact_said`, used on ASR transcripts). The 82.2 % comes from `appears_in`, which PR #5 does not touch, so porting it moves that number by 0. It is ported anyway (it fixes the audio "heard" path) |
| scorer normalisation ~63 misses / ~7 pts | spacing, Tamil sandhi, Hindi spelling | true, and it is the only part that is a scorer fix: Tamil sandhi glide, bound-form joins, numeral variants, `-லிருந்து`, Hindi nukta/chandrabindu/numeral spellings. On test: 82.3 -> 87.1 from the gold edits below, -> **91.6** with these folds (validation 83.3 -> 88.0 -> 92.0) |
| label convention ~68 misses / ~8 pts | "a decision, not a bug" | decided: ranges keep the reply's own words, UPI handles must be spelled, thin lists patched (below). Those are gold edits, not scorer leniency. The remaining convention folds (`a m` = `am`, range connectors/units across languages) are **off**; they would add +3.0 (94.6). The wording-free value column reads 99.2 on both splits |
| "dataset tags are fine (tagger column 99.9 %)" | | **circular.** With gold tags the tagger column is the gold tags scored against themselves (`gold_labels` is built from the audited spans). The independent check is the v3e token tags vs the audited spans: 97.7-99.7 % for the five fact classes, but only 27 % ABBREVIATION, 49 % ID-other, 68 % CARDINAL, 69 % FRACTION, 47 % RANGE (the audits re-classed spans, not tokens) |
| "humans wrote the accepted lists" | | no: Gemma 31B wrote them; two audits and one human review patched them (`eval/data/README.md`) |

**Scorer bugs found (not in the review).**
- `appears_in` let a Hindi last word match the *start* of another word: `दो` (two) passed inside `दोपहर` (afternoon), so "eleven to one" was accepted for "eleven to two". Now vowel signs and ordinal endings only.
- `appears_in` let `six` match `sixty`, `seven` match `seventeen` (Latin last word): now whole word, plural, or an Indic suffix.
- A forbidden reading that was part of an accepted one was exempted by a *character* substring test (`r in a`): now whole words, after folding.
- Value scorer, `p3_score.py`: `पाँच सौ करोड़`, `एक सौ पचास लाख` (hundreds before lakh/crore) were unreadable (lakh/crore multiplied only the last number word); an ID read as a cardinal ("eight thousand eight hundred forty one" for `8841`) was accepted; `double five` and `eighteen hundred` in IDs/phones were rejected; midnight (`पौने एक` = 00:45); a lone `सौ रुपये`; Tamil ordinal dates (`இரண்டாம் தேதி`), `மூன்றாயிரம்` (the lexicon was generated from the renderer's `ta_int`, so it only knew the renderer's spellings), `-தொரு` forms. The gold spoken text now passes it for 98.8 % (test) / 99.1 % (validation) of the facts it can judge; before, 91.9 % / 88.5 % (61 of 749 and 200 of 1742 rejected, measured before the fix).
- `eval/tests/test_p3_score.py` printed `MISMATCH` and could not fail. It asserts now.
- Regressions I introduced and fixed while auditing (kept here because they show why `others` and `validation` are in every control): a `साढ़े`/`half` guard that rejected `G B` in "half G B"; a forbidden-reading exemption that dropped from character to word level and failed `बाईस` inside `बाईसवां`.
- A tempting fix that was **rejected**: letting a lone `सौ`/`हज़ार`/`लाख` start a number made the fuzzy matcher read "card नौ" as crore 9. Only lone hundred/thousand, and never before a number.

**What the scorer still cannot do (documented, not fixed).** `appears_in` is a containment test: `ninety nine rupees` is found inside
`five hundred ninety nine rupees` (7 of 170,133 wrong-fact trials, all Tamil `₹99` inside `₹499`..`₹49,999`). The value column parses the whole number and does
not have this blind spot, which is why the report now shows both. In a RANGE a reading without a currency or unit word cannot tell
"rupees" from "dollars", or days from hours, after it. `fact_said` does not judge EMAIL (3.9 % false accepts on the control, so the value column leaves it out).
Two idioms the value scorer does not read: `पाँच बजने में दस मिनट` (4:50) and `இரண்டே முக்கால்` (2:45).

**Renderer bugs confirmed (hand over to the frontend owner; roughly half of the 47 test misses left with the convention folds on; 115 with the headline scorer, the rest being wording).**
Wrong value spoken: Tamil MONEY with a foreign currency word gets `ரூபாய்` inserted (`115 பில்லியன் ரூபிள்`, `1 மில்லியன் யென்`, `60 மில்லியன் யூரோக்கள்`;
`2,3 மில்லியன் யூரோக்கள்` also reads 23); `6.800 TL` read as 6.80; `₹3.25lac` and `3.25 L` (Tamil) read "2 5 lakh";
`15 சூலை 1903 - 2 அக்டோபர் 1975` gets `இரண்டு ரூபாய்`; `27,067 கோடி` is read "rupees crore" with `ரூபாய்` before `கோடி`.
Ranges read as clock times: `5-9 hrs` (hi), `8 to 14 hrs`, `11 முதல் 13 Nov`, `2 முதல் 11 Nov`, `9 se 18 hrs`, `1 to 8 hrs`.
Symbols lost: `10₹`, `40₹` (rupees), `$17` (dollars), `*121*2#` (second star), `bit.ly/3xYz9` (dot, slash); `2 lack`.
Left unexpanded: `Mon-Fri`, `2nd & 4th Sat`, `மு.ப`, `16:30 hrs` / `14:00 hrs` (`hrs` kept or garbled), `8 bajhe`.
Letters of a code read as a word: `#DSP20931`, `#NOM77120`, `tnreginet.gov.in`, `grievance@tnebnet.org` (the dataset forbids this for the last two).

**Dataset changes** (`eval/curation/clean.py` rules + `data/clean/patches.jsonl`; rebuilt, 1,706 rows; `splits.json` pins the two readmitted rows):
- *Decision 1, keep the reply's own words in ranges.* `rule_keep_source_range_words`: every RANGE fact also accepts the reading with the surface's own connector (`se`, `to`, `முதல்`, `-லிருந்து`), unit word (`days`, `din`, `hrs`, `kg`) and a trailing `tak`. Nothing removed. Only RANGE is covered; other classes were not searched for the same problem.
- *Decision 2, a UPI handle said as one word is wrong.* `rule_upi_handle_spelled`: every accepted reading ending `at okaxis` / `at upi` / `at okhdfcbank` ... becomes its spelled forms (`ok axis`, `o k axis`, `u p i`), the run-together one is forbidden, and the gold sentence says the spelled handle. `paytm` is a name and stays. The scorer no longer folds run-together into spelled either.
- *Decision 3, thin lists.* 17 patches add the 4th reading to every fact the generator's own check flagged (amount with or without the currency word, a Hindi `रुपये` form, one all-English reading). `check_gold` now fails 0 rows (was 21).
- Also: 84 forbidden entries word-for-word equal to an accepted reading removed (no score change); two rows dropped whose "fact" is already spoken words; two rows (`balance:hi-en:0339`, `balance:ta-en:0331`) that had been excluded for failing a check pass now and are back (one extra hi-en row in `test`).
- Left as found: 2 duplicate readings (removing them would break the 4-reading minimum), one row of Tanglish whose connectors the gold invented (`20 30 rupe`).

**Second pass (2026-11-07): the rules, applied to every system.** The folds above were found on one renderer's misses, so they did nothing for an LLM. The problem statement says a written answer matches when it has "the same words in the same order" and that "script, spelling, spacing and punctuation do not matter", Appendix C lets English be "written as they sound in the reply's Indian script", and Appendix B takes digits "in either language", mixed "the way a speaker does". Gold text respelled in those allowed ways fell from 99.9 % to 51.3 % (test). Added, all on by default because they are the rules and not a judgement:
- *Script:* English words in Devanagari or Tamil letters are those words (`फाइव` = five, `एक्स` = x, `டாட்` = dot). Sound-alikes only, never translations. `एट` is "at" in an address or before "the rate", else "eight". Tamil `பி` and `டி` match either of B / P and D / T, without making Latin B equal P.
- *Spacing:* `ABC` = `A B C` (tried after the words as written, so `RAM` can still be `ram`).
- *Spelling:* `रुपए` = `रुपये` = rupees, `ரூபா` = `ரூபாய்`.
- *Digits:* inside PHONE, ID and EMAIL a digit word is that digit in any language. Not in amounts.
- *Heard:* a RANGE whose text was right may pass on its numbers in the transcript (an ASR writes digits). A range read as clock times still fails, because its text failed.
- *Gold:* `bit.ly/3xYz9` no longer forbids "... nine link": the next word really is "link", so every system including the gold failed it.

Controls: gold text 100.0 % (test), 99.9 % (validation). `raw` facts 0 of 865 and 0 of 1,995 (`raw` on all spans rises from 0.7 % to 8.7 % because `SMS` now matches `S M S`, a LETTERS span). Wrong-fact control with the new digit mode, 6,000 draws per class and pair: accepts are the same for plain text and for Indian-script text, and every one inspected is containment (`9876543210` inside `+91 98765 43210`). Respelled gold now scores 98.7 % or more on every respelling tested. `regex@decode` right -> wrong: 0 facts on both splits, 2 non-fact spans on validation (`40Mbps`).

**Still open** (only one): whether to ever report the convention folds (`text.CONVENTIONS`: `a m` = `am`, RANGE connectors/units across languages). With the gold edits above they add +3.0 on test; the headline does not include them.

## Reviewed scoring

`REVIEWED=1 python -m eval.runner.bench score` turns on `text.CONVENTIONS` and adds `extra_readings.json`: readings that follow Appendix B but are missing from the answer list, each with its reason, applied to every system. Report it beside the answer-list number, never instead of it. The file came from reading misses on the test split, so it is an upper bound until the readings go into the gold and Tamil is native-checked.
