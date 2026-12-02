# Open short-form candidates

`candidates.tsv`: 203 rows of short forms and their spoken expansions that are not yet in `frontend/data/short_forms.tsv`,
`name_titles.tsv`, `short_senses.tsv` or `docs/research/proposed_abbreviations.csv`. Nothing here is wired in. A human checks each
row before it goes into a table. Collected 1 Dec 2026, read-only web access, files kept as text under `/tmp/abbr_sources/`.

Rows per language: en 154, hi 35, ta 14.
Rows per source: Wiktionary 135 (en 112, hi 16, ta 7), Wikipedia prescriptions list 33, CLDR 23 (hi 16, ta 7), NeMo 11 (en 8, hi 3), own knowledge 1 (`none (suggested)`).

## How rows were checked against what exists

- Compared case-insensitively, with and without the trailing dot (and `॰` read as `.`), against the four files. 9 rows dropped.
- Also dropped when the form is already a key in `titles.tsv`, `units.tsv`, `measure_units.tsv`, `unit_words.tsv`, `amount_per_units.tsv`,
  `number_per_units.tsv`, `scale_words.tsv`, `months.tsv`, `month_surfaces.tsv`, `weekdays.tsv`, `currencies.tsv`, `symbol_words.tsv`
  (e.g. apt., assn, ave, blvd, tel, kgs, ltr, mph, the Tamil month forms). 31 rows dropped, including `pls` (already caught by the
  `re:^pl+[sz]+e?[sz]*$` row) and `dob` (an acronym row exists).
- The remaining unit-like rows (kcal, rpm, gwh, mcg, the CLDR Hindi/Tamil unit forms) are marked "check measure_units.tsv": the unit
  tables may handle them under another key.
- Expansions are copied from the source entry. A few `notes` add a second sense from my own knowledge and say so.

## Sources

| Source | URL | Licence | Taken | Rows |
|---|---|---|---|---|
| Wiktionary, "English abbreviations" category (8,668 titles); each chosen entry's definition read from its wikitext | https://en.wiktionary.org/wiki/Category:English_abbreviations | CC BY-SA 4.0 (also GFDL) | forms an Indian service reply could contain | 112 |
| Wiktionary, "Hindi abbreviations" and "Hindi initialisms" | https://en.wiktionary.org/wiki/Category:Hindi_abbreviations | CC BY-SA 4.0 | month forms, university, Uttar Pradesh, km, doctor, a few initialisms | 16 |
| Wiktionary, "Tamil abbreviations" and "Tamil initialisms" | https://en.wiktionary.org/wiki/Category:Tamil_abbreviations | CC BY-SA 4.0 | months (mostly already known), km, UN, UP, UTC | 7 |
| Wikipedia, List of abbreviations used in medical prescriptions | https://en.wikipedia.org/wiki/List_of_abbreviations_used_in_medical_prescriptions | CC BY-SA 4.0 | dosing and dosage-form abbreviations common on Indian prescriptions | 33 |
| Unicode CLDR (`cldr-dates-full`, `cldr-units-full`; hi, ta, en-IN), via the cldr-json repository | https://github.com/unicode-org/cldr-json | Unicode License v3 | hi weekday abbreviations, hi and ta short unit forms, ta weekday abbreviations | 23 |
| NVIDIA NeMo-text-processing, `en/data/whitelist/tts.tsv`, `en/data/measure/unit.tsv`, `hi/data/whitelist/abbreviations.tsv` (read via a CDN mirror of the repo) | https://github.com/NVIDIA/NeMo-text-processing | Apache-2.0 | Drs., Esq., int'l, ~, a/c number, a few units, 3 Hindi titles | 11 |

CLDR: I fetched the `@latest` npm build; the exact version was not recorded.

## Skipped, and why

- NeMo `tts.tsv` (3,889 lines): almost all letter abbreviations (A.B. -> AB, "ATMs" -> "ATM's"), Greek letters, tech brand names. NeMo `alternatives.tsv`,
  `lj_speech.tsv`, `symbol.tsv`, `currency_major.tsv`, `quantity_abbr.tsv`, `address_word.tsv`, Hindi `unit.tsv`, `currency.tsv`: titles, months, weekdays, currencies and SI units that the lexicon or
  unit tables already hold. The NeMo Hindi unit table is Devanagari spoken forms of Latin units (kg -> किलोग्राम), already in `measure_units.tsv`.
- Wiktionary English category: most of its 8,668 titles are letter initialisms, digit forms (1st, 24/7), grammar and library abbreviations, or plain words. I did not review them all; I looked at the 2,501 lowercase short ones and picked by domain.
- Hindi grammar and dictionary abbreviations (पु॰, स्त्री॰, यौ॰, प्रा॰, सं॰, फ़ा॰, पुर्त॰): not in agent replies.
- Hindi and Tamil party acronyms (राजग, राजद, सपा, इसरो, पीटीआई, இதேகா ...): said as words, not expanded. Two are kept as low priority.
- CLDR single-letter weekday forms (hi र सो मं, ta ஞா தி, en-IN Su Mo): too ambiguous. CLDR en-IN already matches the English forms the lexicon has (hrs, mins, yrs, mths, wks, kph are in `measure_units.tsv`).
- RBI annual-report abbreviation lists, bank-exam sites (Testbook, Amritt, learningindia.in, affairscloud): no open licence stated, and they are letter acronyms (CRR, NPA, NEFT).
- eSpeak NG hi/ta dictionaries (GPL-3.0-or-later), Festival (mixed, MIT-style but no Indian abbreviation lists), MaryTTS (LGPL), Coqui TTS (MPL-2.0, English cleaners only: Mr, Mrs, Dr ... all known): not collected; eSpeak is copyleft and was not opened.
- Indian government open data portals: I found no glossary under GODL-India with short-form expansions. Not collected.
- Hinglish and Tamil-English chat spellings: no open licensed list found. The lexicon's own list is larger than anything I could source, so no rows added.

## Check before using

- **Licence.** Wiktionary, Wikipedia: CC BY-SA 4.0 needs attribution and share-alike. A word list of facts is thin, but a human decides whether the lexicon needs a credit line. CLDR (Unicode v3) and NeMo (Apache-2.0) need the notice kept. This repo is private and must stay so.
- **Source.** Almost all rows are one-source and unreviewed by a second reader. Wiktionary senses are sometimes UK/US-flavoured (centre vs center, neighborhood).
- **Ambiguous forms** (`ambiguous = yes`): rm, chg, qtr, rcd, rec'd, pkg, ppd, reg, resp, std, stat, a.c., p.c., o.d., h.s., t.d.s. (tax TDS), s.o.s., eod, ytd, est., temp, u/r/y (chat letters), and the Hindi weekday words (सोम, मंगल, बुध, गुरु, शुक्र, शनि are also ordinary words), मि॰, वि॰. These need a number or neighbour cue or the tagger guard.
- **Hindi sign.** CLDR and Wiktionary write Hindi abbreviations with `॰` (U+0970), not `.`. The loader strips edge dots only, so these keys will not match a text that uses a plain full stop.
- **Wiktionary vs Indian use.** `ppd` (postpaid; telecom also says prepaid), `ytd` (yesterday; statements mean year to date), `cr` is already known. `kcal` comes out as "kilo calory" from NeMo; "kilo calorie" is the usual reading.
- **Own knowledge.** One row, `sr. no.`, is `none (suggested)`.

## 30 most useful new rows

Ordered by how often an Indian service reply is likely to carry them.

1. appt -> appointment (health)
2. attn -> attention (delivery)
3. dlvy -> delivery (delivery)
4. tkt -> ticket (travel)
5. svc / svcs -> service / services (banking)
6. pmt -> payment (banking)
7. rcpt -> receipt (banking)
8. reg -> registration (government; ambiguous)
9. dec'd -> deceased (government)
10. hosp -> hospital (health)
11. rgds -> regards (letters)
12. w/ and w/out -> with / without (general)
13. b/w -> between (general)
14. fwd / fwdd -> forward / forwarded (general)
15. contd / cont'd -> continued (general)
16. flr -> floor (address)
17. jct -> junction (address)
18. hwy -> highway (address)
19. bdrm -> bedroom (address)
20. t.d.s. / t.i.d. -> three times a day (health; t.d.s. ambiguous)
21. b.i.d. -> twice daily (health)
22. p.r.n. and s.o.s. -> as needed / if there is a need (health)
23. a.c. / p.c. -> before / after meals (health; ambiguous, needs a dose context)
24. gtt / gtts -> drops (health)
25. noct. -> at night (health)
26. उप्र / उ॰प्र॰ -> उत्तर प्रदेश (hi address)
27. कि॰मी॰, कि॰ग्रा॰, घं॰, ली॰ -> किलोमीटर, किलोग्राम, घंटे, लीटर (hi, only after a number)
28. जन॰ ... दिस॰ -> January ... December in Hindi (hi dates)
29. विवि -> विश्वविद्यालय (hi)
30. மார்., ஞாயி., திங்., செவ்., புத., வியா., வெள். -> Tamil month and weekday forms (ta dates)
