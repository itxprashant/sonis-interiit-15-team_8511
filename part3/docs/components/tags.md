# Tags

The 14-class set (`TAGGER_CLASSES`): the eval gold, the 425-row token gold, the harvest and `gemma_v1` use it. Every token gets **one TAG and one `lang`**. Sources of truth:
`shared/semiotic.py` (`TAGGER_CLASSES`, `TAGGER_LANGS`) and the Gemma labelling prompt
`dataset_generation/data/gemma_labels/prompt.py` (`TAGS`, `LANGS`, full rules, prompt v3e).
If this file and the code disagree, the code wins. Fix this file.

The definitions below are v3e, the ones `gemma_v1` was labelled with. Later prompts moved them to what the eval set scores: a range joined by a word
(`4 se 7 baje`) is one RANGE (`tagger/experiments/two_level/p1/definition_diff.md`).

Which label set is which (the picture: `docs/part3_overview.md`):

- **14 classes** (this page): `shared/semiotic.py`. The runtime tagger's leaves fold onto them with `tags_v7.TO14`.
- **v16 / v7 leaves**: the final tagger (final_v7 `B_s4`, `tagger/v7.py`) is trained on schema v7 (`docs/components/tags_v7.md`) and emits v16 renderer labels over 15 leaves. v16 leaves are prompt v5a's (`docs/components/tags_v5.md`).
- **v6**: per-span context attributes, `m_ind` only (`docs/components/tags_v6.md`).

## TAG: 14 values

When more than one tag could fit, take the **first** that applies, in this order:
`RANGE · MONEY · MEASURE · DATETIME · PHONE · EMAIL · ID · ORDINAL · FRACTION · CARDINAL · LETTERS · ABBREVIATION · NAME · PLAIN`

| Tag | What it is | Examples | Not this tag |
|---|---|---|---|
| `RANGE` | Two numbers joined by a dash or slash, with their shared currency, scale or unit; also scores | `2-3` · `₹500-1000` · `₹2-3 lakh` · `4-7 PM` · `10-12 Nov` · `10-15%` · `2015-16` · `4.9/10` | A range joined by a word (`4 se 7 baje`, `10 Nov to 12 Nov`) = two facts with a PLAIN word between |
| `MONEY` | An amount: currency mark or word + number + scale word, as one span; a per-unit price including `per`/`/` + unit; a bare number right after a money word (`EMI 12,000`) | `₹4,500` · `Rs. 1,20,000/-` · `₹2.5 cr` · `2.5 lakh rupaye` · `INR 499.00` · `₹499/month` · `3 லட்சம் ரூபாய்` | Surrounding words (`balance`, `fee`) stay PLAIN; `5 lakh acres` = MEASURE; `₹500-1000` = RANGE |
| `MEASURE` | Number + unit, percent or duration (unit inside the span, Tamil case endings kept) | `2GB` · `1.5 kg` · `7.25%` · `18 percent` · `3 din` · `20 minutes` · `2 நாள்` · `48 மணி நேரத்தில்` | Counts of things (`3 tickets` = CARDINAL + PLAIN); a unit word with no number = PLAIN |
| `DATETIME` | Calendar date, clock time or year; clock words and AM/PM inside | `15 Nov` · `15/08/2025` · `2025-08-15` · `11/26` (expiry) · `4:30` · `4.30 PM` · `9 baje` · `7 மணிக்கு` · `16:30 hrs` · `2019` · `4:30க்கு` | Weekday or month alone, `subah`/`shaam`/`காலை` (PLAIN); a case suffix as its own token (PLAIN); durations (MEASURE) |
| `PHONE` | A telephone number, every group of it | `9876543210` (as a phone) · `+91 98765 43210` · `1800-103-1906` · `044-2345 6789` | 10-digit PNR / account / order number, OTP (ID) |
| `EMAIL` | Email address or UPI ID (anything with `@`) | `meena.k@gmail.com` · `rahul.sharma@oksbi` · `priya99@ybl` | Web address without `@` (ID) |
| `ID` | Any other code read character by character | PNR `4521873690` · OTP `482913` · `XXXX4521` · `MH 12 AB 1234` · `OD-45123987` · `#TKT8841` · `SBIN0001234` · `ABCPS1234F` · `6E-2134` · train `12951` · pincode `560001` · `FIRST150` · `www.irctc.co.in` | The word that introduces it (`PNR`, `OTP`: LETTERS or PLAIN); seat / platform / gate numbers (CARDINAL) |
| `ORDINAL` | A rank or position with an ordinal ending | `1st` · `21st` · `3वां` · `21वीं` · `3வது` · `10ஆம்` | Day inside a date (`5th Nov` = DATETIME); `3 வது` with a space (CARDINAL + PLAIN) |
| `FRACTION` | A fraction on its own, not followed by a unit | `1/2` · `½` · `1½` · `2 1/2` · `3/4` | `½ kg` (MEASURE); `56/100` (RANGE); `15/08` (DATETIME) |
| `CARDINAL` | Any other number written in digits | `seat 23` · `platform 4` · `3 tickets` · `1.5` · `24x7` · `-5` · `press 1` · `Class XII` | Number words in letters (`ek`, `five`, `ஆயிரம்`) are PLAIN unless inside MONEY / MEASURE / DATETIME |
| `LETTERS` | A token spoken letter by letter (capitals; also well-known lowercase Latin acronyms) | `OTP` · `PNR` · `KYC` · `EMI` · `UPI` · `IFSC` · `SBI` · `HDFC` · `IRCTC` · `otp` · `emi` | Capitals spoken as a word (`PIN`, `PAN`, `SIM`, `NEFT`, `ISRO`: PLAIN); short forms (`Govt`, `A/c`: PLAIN); Hindi words in caps (`HAI`: PLAIN hi); codes with digits (ID) |
| `ABBREVIATION` | A title before a name | `Mr` · `Mrs` · `Ms` · `Dr` · `Prof` · `Smt` · `Shri` · `श्री` · `श्रीमती` · `திரு` · `திருமதி` | Honorifics after a name (`ji`, `sir`, `anna`: PLAIN) |
| `NAME` | A person's given name, surname or nickname, any script; every token of a full name | `Meera` · `Laxmi Iyer` · `Karthick` · `கார்த்திக்` · `Imran Qureshi` | Places, brands, companies, institutions (PLAIN or LETTERS); epithets (`bhai`, `boss`: PLAIN) |
| `PLAIN` | Everything else: words in any script, punctuation, emoji, honorifics, places, brands, number words in letters, standalone suffix tokens | `aapka` · `hai` · `account` · `உங்க` · `ji` · `Chennai` · `Paytm` · `PIN` · `subah` · `ek` · `meeting-ல` · `ko` / `க்கு` after a fact | Anything with digits, `@` or a currency mark, unless clearly not a fact (`iPhone15`) |

Every token of a multi-token fact gets the same TAG and the same `lang` (`₹2.5 lakh` → `MONEY hi`, `MONEY hi`).

**Part 3 official facts** (Appendix B) map onto these tags: amount = `MONEY`; date and time = `DATETIME`; ID = `PHONE`,
`EMAIL`, `ID`; name = `NAME`. A `RANGE` of money, dates or times holds two official facts. `CARDINAL`, `ORDINAL`,
`FRACTION`, `MEASURE`, `LETTERS` and `ABBREVIATION` matter for the pipeline, but they are not scored as facts.

## lang: 3 values

`hi`, `en`, `ta`. In `hi-en` replies `ta` is never used; in `ta-en` replies `hi` is never used.

| Token | lang |
|---|---|
| PLAIN word | The language the word is **spoken in** (2 Dec): roman Hindi `hi`, roman Tamil `ta`, English `en`. An Indian word in Latin letters is `hi` / `ta` even inside an English sentence (`2 Paneer Tikka and 1 Butter Naan`: paneer, tikka, naan native; butter `en`), so it is transliterated and voiced the Indian way; English loanwords Indians say the English way (bill, order, number) and brands stay `en` (`dataset_generation/data/final_v7/spoken_lang.py`; suite family `spoken_lang`). Devanagari is `hi`, Tamil script is `ta` (even `பஸ்`). Homographs go by meaning (`the` = थे `hi`, `main road` `en`). English stem + glued Tamil suffix (`meeting-ல`) `en`; a standalone suffix `ta`. Tokens with no letters or digits take the previous token's lang |
| `ID`, `PHONE`, `EMAIL`, `LETTERS` | always `en` |
| `ABBREVIATION` | `en` for Mr/Mrs/Ms/Dr/Prof; `hi` for श्री/श्रीमती; `ta` for திரு/திருமதி |
| `NAME` | the reply's native language: `hi` in hi-en, `ta` in ta-en |
| Number facts (`MONEY RANGE MEASURE DATETIME CARDINAL ORDINAL FRACTION`) | The language the number is **read** in. The first rule that applies wins. (1) A native cue inside or right after the span (Devanagari/Tamil script, `baje`, `mani`, `rupaye`, `latcham`, `kodi`, `din`, `saal`, `naal`, ...) → native. (2) `AM`/`PM`/`hrs` inside or right after → `en`. (3) Otherwise look at the 2 nearest PLAIN words on each side, skipping facts and names: the majority decides, and a tie goes to the first word after the fact. English unit words and month names do not count |

For Part 3 scoring, a number's `lang` is only the **tag**. Appendix B accepts a reading in either language of the
pair, so a reading in the other language is not a fact error.

## Not tags (obsolete or other sets)

| Set | Status |
|---|---|
| p3 labels (31: `HI EN TA NAME ABBR`, `B-AMT.hi`, ...) and p3 markup (`{raw\|amt.hi}`, `[english]`, `<Name\|native>`, `{{AMOUNT.hi}}`) | **Obsolete** as a tagging target. The old regex renderer that read them through a 14-tag adapter was removed 2026-11-29 |
| Aliases (`DATE`, `TIME`, `YEAR`, `SCORE`, `IDENTIFIER`, `DECIMAL`, `ROMAN`, `PUNCTUATION`) | Not tags. They fold into the 14 (DATE/TIME/YEAR → DATETIME, SCORE → RANGE, DECIMAL/ROMAN → CARDINAL, ...); the code that did it (`shared.semiotic.canonicalize()`) was removed on 29 Nov. |
| Scorer buckets (the old Part 3 scorer, removed; `docs/archive/README.md`) | A coarser **eval** grouping (e.g. ordinal, fraction, measure, range all scored as CARDINAL). Not a tag set |
