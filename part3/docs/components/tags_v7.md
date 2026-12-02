# Tag schema v7: the final tagger's tags

The tag set of the final system (the final_v7 tagger C3, `B_s4` warm-started on more data, `tagger/v7.py`, + the span renderer `frontend/renderer/`). Source of truth, in this order:
`shared/tags_v7.py` (schema, value definitions, shape gates), `dataset_generation/data/final_v7/prompt.py` (labelling prompt v7a =
prompt v5a + the approved conventions), `dataset_generation/data/final_v7/lang_rule.py` (reading-language rules as code), and
`docs/plans/final_tagger_conventions.md` (one rule per disputed form). Run plan: `docs/plans/final_tagger_run.md`.
If this page disagrees with the code, trust the code.

v7 keeps v5a's 15 leaves (`tags_v5.md`) and v6's two levels (`tags_v6.md`). It adds: the `PARENT.LEAF[.VALUE]` label string, BIO
starts so adjacent facts stay apart, five context subheads (v6 had three values), the shape gates in the schema module, and a
relative reading language.

## Label string

One string per token, BIO-prefixed, plus a reading language per token:

```
O                      a plain word
B-NUM.MONEY            first token of a MONEY span;  I-NUM.MONEY  the rest
B-NUM.ORDINAL.fem      the context value is the third part (absent = default; `default` is never written)
B-CODE.ID.as_number    B-NUM.SCORE.by    B-CODE.EMAIL.person    B-NUM.MEASURE.metre
B-ABBR.SHORT           B-ABBR.TITLE      B-NAME                 (NAME has no leaf part)
```

On disk a row keeps `tags` (v16 leaf per token, PLAIN outside spans), `langs` (absolute `hi` / `ta` / `en`) and
`spans` `[{i, j, leaf, s}]`. `s` is `LEAF.value`, `LEAF.*` (value unknown) or `LEAF.a|b` (partial label over a and b). `spans`
decides span edges: two adjacent facts of the same leaf stay two spans (convention B26). Helpers: `label`, `parse_label`,
`row_labels`, `spans_from_labels`, `check_row`, `allowed`, `targets`, `to_v16`, `to_v14`.

The tagger's output is not this string but the v16 renderer label: `HI` / `EN` / `TA` for a plain word and `B-` / `I-<leaf>.<lang>` for a span
(`B-MONEY.hi`), with the context value in a separate `attrs` list (`tagger/v7.py`, `to_labels`).

## Parents, leaves, subheads

| PARENT | leaves | subhead (name) | values (`default` first) |
|---|---|---|---|
| NUM | MONEY, MEASURE, DATETIME, RANGE, SCORE, CARDINAL, ORDINAL, FRACTION | ORDINAL (form) | default, fem, obl, date |
| | | SCORE (relation) | default, for, out_of, by, ratio, versus |
| | | MEASURE (glued) | default, metre, minute, km, karat, litre |
| CODE | PHONE, EMAIL, ID, LETTERS | ID (form) | default, as_number, address |
| | | EMAIL (owner) | default, person |
| ABBR | TITLE, SHORT | | |
| NAME | (none) | | |

`default` = read the span the way its written shape says. `SHORT.sense` was dropped (short-form senses stay in the renderer).
The 14-class view is derived: `TO14` maps TITLE and SHORT to ABBREVIATION and SCORE to CARDINAL (`to_v14`); `to_v16` returns the leaf.

### Values

| value | when | example |
|---|---|---|
| `ORDINAL.fem` | read in Hindi; the noun is feminine (aapki, thi, gayi; kist, baar, tareekh, class, EMI, rank) | aapki 4th kist, 2nd baar |
| `ORDINAL.obl` | read in Hindi, masculine, oblique case (a postposition follows) | 10th floor par, 3rd din se |
| `ORDINAL.date` | a day of the month that stays ORDINAL (usually the span is DATETIME) | 20th ko, 3ஆம் தேதி |
| `SCORE.for` | runs for wickets | 187/4 |
| `SCORE.out_of` | marks or a rating out of a maximum | 8/10, 4.5/5 |
| `SCORE.by` | "X by Y" | BP 130/85, 2x3 |
| `SCORE.ratio` | "X is to Y" | 16:9, 1:2 mix |
| `SCORE.versus` | a tally between two sides | 2-1 se jeete |
| `ID.as_number` | a short label number said as one number | coach B2, seat 23A, Section 498A |
| `ID.address` | a house or plot number with a slash, read "X by Y" | 122/79, H.No. 4/12 |
| `EMAIL.person` | the local part is a person's name | sneha.iyer@okaxis |
| `MEASURE.metre` / `minute` | number + `m` | 25m walk / 10m wait |
| `MEASURE.km` / `karat` | number + `k` | 5k run / 22k gold |
| `MEASURE.litre` | number + `L` / `l` for a liquid | 2L bottle |

The full definitions (pasted into the value-pass prompt) are `DEFINE` in `shared/tags_v7.py`.

Not a v7 value: `ID.model` (a product, model or medicine number said as the name is said: iPhone 15, Dolo 650, Boeing
737-800) is assigned by the planner (D14), not the tagger. Definition, gate and evidence for a v8: `docs/plans/tags_v8_id_model.md`.

### Shape gates (`allowed(leaf, words, lang)`)

The gate lists the values legal for a span's surface. The training targets, the decoder mask and the prompt all use it. Illegal
values fall back to `default`.

- ORDINAL: hi allows all four values (fem and obl never over a written masculine Devanagari ordinal such as 5वां); ta allows default and date; en allows default only.
- SCORE: `/` allows for, out_of and by; `:` allows ratio, versus and by; `-` and `vs` allow versus (a dose 1-0-1 is not a tally); `x` allows by.
- ID: `as_number` needs a 1-3 digit run with a Latin letter (no 4+ digits, no flight or vehicle code, no version); `address` needs `x/y`.
- EMAIL: `person` needs two Latin letters in a row in the local part.
- MEASURE: a non-default value needs a number + one unit letter `m` / `k` / `l`.

## Reading language

A token's language is stored absolute (`hi` / `ta` / `en`). The tagger works with the relative form (`native` / `en`) from the
row's pair (`relative`, `absolute`): Part 3 replies are sampled per pair, so a new pair needs no new class.

- Words (PLAIN, SHORT): the language of the word itself; for a PLAIN word in Latin letters, the language it is spoken in (2 Dec: an Indian word in an English sentence is native, see tags.md). Devanagari is hi and Tamil script is ta, including loanwords. An English word with a glued Tamil suffix (`ticket-ஐ`) is en (C1). Collisions are decided by meaning (`main` is hi as मैं but en in `main gate`, C6).
- ID, PHONE, EMAIL and LETTERS are en.
- TITLE and SHORT: Latin forms are en; Devanagari or Tamil-script forms are native (C5).
- NAME takes the pair's native language.
- Number facts (MONEY RANGE SCORE MEASURE DATETIME CARDINAL ORDINAL FRACTION) are decided once per span. The first rule that applies wins:
  0. A weekday range (`Mon-Fri`) is en (B7).
  1. Native cue: native-script text inside the span, a cue word inside or right after it (baje, mani, rupaye, din, ghante, naal ...), or `se` / `tak` joining a RANGE. A native suffix glued to an English clock cue (`7 PM-க்கு`) does not count (C2).
  2. English clock cue: AM / PM / hrs inside the span or right after it.
  3. Otherwise, the 2 nearest plain words on each side. The majority wins; a tie goes to the first word after the span. Unit words, month names and the range word `to` do not count (prompt v5a rule 3 and `tagger/rule_tagger.py`; the coded check in `lang_rule.py` does not skip them).

Rule 1 beats rule 2 (`4 se 7 PM` is native). The training-data fixes (`final_v7/fixes.py`, F1) apply rules 0-2 only. Rule 3 is left
to the readers because the coded version disagreed with rows the readers had accepted. `python -m eval.curation.lang_rule
--set S --file F` lists the gold spans that differ from the rules.

## Decided conventions (summary)

The full table with evidence is `docs/plans/final_tagger_conventions.md`. The main rules:

| topic | rule |
|---|---|
| ranges (A1) | a word-joined range (`6 se 8 kg`, `10 am to 6 pm`, `X முதல் Y`) is ONE RANGE including the joiner; a closing word after it (`tak`, `வரை`, `ke beech`) is PLAIN |
| short forms (A2, B3, B4) | a short form said in full (`Txn`, `Qty.`, `A/c`, `pls`, `p.a.`, `FY`, `Dr` debit, `St.`, `min` minimum, `No.` before a number) is SHORT; TITLE only right before a person's name; `Dr.` with no name is SHORT ("doctor") |
| NAME (B5, B6) | a person only. Institutions, streets, places, brands and works are PLAIN; a common word that is also a name (`abhi`, `khushi`, `zara`) is PLAIN in its own language |
| ordinals and dates (B1, B2) | an ordinal before a noun is ORDINAL; a day of the month (`20th ko`, `1ஆம் தேதி`) and `d/m` with a date cue (`1/3 tak`) are DATETIME; FRACTION is for shares and parts |
| what sits inside a span (B8, B9) | a closing date or clock word (`tareekh`, `baje`, `மணிக்குள்`) is inside; a number word + unit (`do din`, `ஒரு மணி நேரம்`) is one MEASURE |
| number words (B10) | a number word alone, or a unit with no number, is PLAIN |
| durations (B11) | `2:30 ghante` is MEASURE |
| `Nk` (B12) | race or distance → MEASURE; count → CARDINAL; MONEY only with a currency or money context |
| fiscal years (B13) | `FY` / `AY` SHORT + `2024-25` RANGE; `FY24` DATETIME; `Q3` LETTERS |
| phones (B14) | dialled short numbers (`112`, `1930`, `14567`) are PHONE; account and card numbers are ID |
| codes (B15, B20-B22, B27) | `ext.` SHORT + number ID; `x/y` house numbers ID (`ID.address`); seat or coach codes with a letter ID; `Article 21` CARDINAL but `498A` ID; a vehicle number is one ID |
| spelled words (B16, B17) | `UPI ID`, lowercase `otp` / `upi` / `id` are LETTERS; `PIN`, `PAN`, `SIM` (said as words) are PLAIN |
| doses (B18) | `1-0-1` is SCORE |
| mixed numbers (B19) | `1 1/2 cup` is one span |
| BHK (B23) | `2` CARDINAL + `BHK` LETTERS |
| salaries (B24) | `LPA` and `Cr` amounts are MONEY |
| lone symbols (B25) | a lone `@` is PLAIN; a lone `ரூ.` is SHORT |
| adjacent facts (B26) | two facts are two spans (date + time, IFSC + account) |

Reading styles fixed with the conventions: vehicle numbers are read digit by digit after the letters; `x/y` house numbers are read
"122 by 79"; two-digit years (`'26`) are read as the two-digit number.

## Where the labels live

- Gold overlays on the eval sets: `eval/data/labels_v7/{val,test,devr,hw}.jsonl` plus `*.decisions.jsonl`. Build and check them with `python -m eval.curation.labels_v7 check --set S --file F` and `python -m eval.curation.labels_v7 build` (`eval/data/labels_v7n/` adds the NAME pass). Eval text fixes still go in `eval/data/clean/patches.jsonl`.
- Training data: `dataset_generation/data/final_v7/` (README, MANIFEST). Stored rows are relabelled by Gemma and Qwen, and rows are kept only when both models agree. Fixes F1-F4 in `fixes.py`: number-span lang by rules 0-2; `No.` + number → SHORT; lowercase acronyms → LETTERS; lists split one span per item. B_s4 was trained under prompt v7a (NAME = a person only, B5). The later retrain prompts `prompt_v7b.py` (NAME = any proper noun, convention #9) and `prompt_v7c.py` (products, Unicode math, homographs) change those lines; their SHAs are in `MANIFEST.md`.
- Trainer and variants: `tagger/experiments/final_v7/`. Variant A puts the language in the level-1 CRF; variant B uses a separate language head. Both are relative.
