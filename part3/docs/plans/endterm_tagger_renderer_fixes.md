# Endterm tagger + renderer fixes (30 Nov, before the freeze)

Branch `fix/endterm-tagger-renderer` (off `endterm` + `origin/main` d1659d2d). Freeze: **1 Dec 23:59 IST** (extended by 24 h on
30 Nov); go/no-go on the retrained tagger at **1 Dec 18:00**. If the retrain is not ready or fails its gate, the freeze ships B_s4
with the Stage 1 fixes. With the extra day: three seeds of the retrain, the eval gold relabelled under NAME = any proper noun
(same two-model pass), and one more data mix if a regression family fails.

## The misses

Found on the Bhojpuri bench (`bho_test/out/bho_val`, 654 validation rows, Hindi proxy) and checked with fixed labels through the
span renderer (29 Nov). "Right label" = the renderer output when the tagger is right.

| # | miss | tagger -> output | right label -> output | train_v7 today | fix |
|---|---|---|---|---|---|
| 1 | mixed fraction split | `3 1/2` CARDINAL + FRACTION -> "तीन आधा" | one FRACTION -> "साढ़े तीन" | 10 bare mixed fractions as one span | tagger data; renderer/planner merge as a net |
| 2 | 4-5 digit count as ID | `76729 जाना` ID -> "seven six seven two nine" | CARDINAL -> "छिहत्तर हज़ार ..." | 4-5 digits: ID 6,670, CARDINAL 1,934 | tagger data (contrast pairs); planner cue rule as a net |
| 3 | slash fraction + unit | `1/4 कप` MEASURE -> "एक चार कप" | MEASURE is the convention (819 rows); the renderer misreads it | consistent | renderer |
| 4 | bare clock `2.45` | CARDINAL -> "दो दशमलव चार पाँच" | DATETIME -> "पौने तीन बजे" | `d.dd` DATETIME 551 | tagger data with a time cue; planner cue rule as a net. No cue = ambiguous, left alone |
| 5 | Bhojpuri `आ` ("and") as range joiner | `20 आ 6.7 लीटर` one RANGE | the renderer copes | `आ` never in a RANGE | tagger data |
| 6 | Bhojpuri words as NAME | `रउआ` (20), `आजु` (5) | PLAIN | no Bhojpuri rows | planner word list now; Bhojpuri rows in training |
| 7 | Devanagari unit abbreviation | `33 किमी` -> "किमी" (all 17 MEASURE misses) | `33 km` -> "किलोमीटर" | n/a | renderer |
| 8 | LETTERS lower-cased | `CBSE` -> "cbse" | same with the right label | n/a | renderer |
| 9 | proper nouns | NAME is a person only (B5) | NAME = any proper noun | relabel | convention v7b + relabel (product numbers stay `ID.model` from planner D14) |

## Stage 1: renderer and planner (deterministic, ships regardless)

- **R1 (#3)** MEASURE with a fraction amount (`1/4 कप`, `6 1/2 कप`, `2/3 cup`); kitchen and household units in
  `measure_units.tsv`; an unknown unit after a fraction keeps the fraction reading, never digit by digit.
- **R2 (#7)** `X!` Devanagari abbreviations in `measure_units.tsv` expand (`किमी`, `सेमी`, `मिली`, `किग्रा` ...).
- **R3 (#8)** LETTERS keep the letters (`CBSE` -> "C B S E" / the language's letter names), never lower-cased.
- **R4 (#1 net)** CARDINAL followed directly by a proper FRACTION (`a < b`) reads as one mixed fraction.
- **R5 (#6)** Bhojpuri / Awadhi function words (`function_words.tsv`, tag `bho`) are never NAME (planner decision).
- **R6 (#2, #4 nets)** planner decisions: a 4-5 digit ID with no ID cue and a count noun after it -> CARDINAL; `h.mm`
  (h <= 23, mm <= 59) next to a time cue -> DATETIME. No cue: unchanged.
- **R7 (#5)** a RANGE whose joiner is not a range word is read as its parts.

Each fix: golden `example(...)` lines and pytest cases; a `docs/wrong_cases.md` row removed when fixed. Gate: no output change on
`eval/data/clean` validation and dev-R that is not one of these fixes (diff listed in the LOGBOOK entry).

## Stage 2: training data (one retrain for all of #1, #2, #4, #5, #6, #9)

Provenance (PS §9): carrier text from existing rows or open models (Gemma 4 31B, Qwen3.8-27B); values and labels from code or
both models agreeing. Claude writes code and tests, never training text.

- **Value swaps (code, over existing rows; labels exact by construction):** CARDINAL before a count noun -> 1,000-99,999;
  ID after an ID cue -> 4-5 digits (contrast); bare FRACTION -> mixed `w a/b` as one span; MEASURE fraction amounts -> mixed;
  DATETIME times next to a time cue -> `h.mm`; decimals in unit / rating context keep their class. Every swapped row passes
  `gates.py`. Held-out vocabulary (count nouns, units, time cues listed in the regression suite README) is never used.
- **Generated cells (`cells.py` / `write.py`):** minimal pairs count vs ID, mixed fraction with / without unit, `h.mm` with
  cue vs decimal, `आ` / `और` / `and` between numbers vs real ranges, Bhojpuri replies (both models label; a native reads a
  sample), proper nouns of every kind (people of many nationalities, places, organisations, brands, products, medicines, works).
- **NAME relabel (#9):** convention B5 becomes "NAME = any proper noun" (prompt v7b). Candidate rows found by code (capitalised
  words off sentence start, gazetteer hits, product shapes, NAME / ID / CARDINAL / LETTERS spans next to a capitalised word) plus a
  5k random sample; Gemma + Qwen NAME-only pass; a span becomes NAME only if both agree; disputed tokens are masked out of the
  loss, not the row dropped.

## Stage 3: the tagger regression suite (decides whether the retrain fixed it)

`tagger/tests/regress/`: hand-written probe replies (tests, not training text), one family per miss, each with
- **target** rows (the miss and its near neighbours: other count nouns, other units, other time cues, hi / bho / ta),
- **contrast** rows that must keep the other label (a real ID after `order`, a decimal `2.45 kg`, a real range `7 से 26`,
  a person named Asha vs the word `आशा`), so flipping everything to one label fails,
- **held-out** rows built only from vocabulary the augmentation never uses (the "similar cases" check).

Each row states the expected label of its key tokens (other tokens free) and, where the renderer is involved, the expected
spoken words. `python -m tagger.tests.regress.run --tagger <ckpt>` reports per family and kind (target / contrast / held-out),
token-label and end-to-end. B_s4 is run first: the suite must fail on the misses (it is sensitive) before it judges a retrain.

**Retrain gate.** Per family: target and held-out >= 90% (and >= B_s4 + 30 points where B_s4 fails), contrast >= B_s4 - 2
points; v5dev non-NAME macro-F1 >= B_s4 - 0.3; dev-R spans@e2e facts >= B_s4 - 0.3; Bhojpuri and clean validation facts hold
or improve. A family that fails: change the mix (more swaps or cells for that family, or drop the rows that teach the
opposite), retrain, rerun. The suite rows never enter training.

## Log

- **30 Nov 00:00** branch made from `endterm` 47d33761 + merge of `origin/main` d1659d2d (conflicts: LOGBOOK union; `plain.py`
  imports). Main brought planner D14 (`ID.model`: iPhone 15, Dolo 650, A320neo read in English), so #9 keeps product numbers
  to D14 and only relabels the name words.
- **Stage 1 done (local):** renderer R1 (fraction amounts + kitchen units, unknown unit keeps the fraction), R2 (`X!` unit
  abbreviations expand), R3 (spelled acronyms are not shouted words), R7 (chain link `parts` for a non-range joiner); planner
  D15 (mixed fraction), D16 (`bhojpuri_function_words.tsv`, 72 words), D17 (head count), D18 (dotted clock). With gold labels
  over clean validation + test: 1 row changed (R7, Tamil `14 hour 15 hours`, now said in Tamil); D15-D18 fire 0 times on gold
  labels (they repair tagger errors). Renderer: a NAME labelled `en` keeps its Latin spelling (no change today: every gold NAME
  is hi / ta). Tests: 897 passed locally (frontend, shared, regress, final_v7).
- **Stage 3 suite done:** `tagger/tests/regress/` 329 cases (9 families x target / contrast / held-out); gold fake tagger
  100%, all-PLAIN 0% on targets. Its rows and the Bhojpuri set are now in `mine.py: eval_guard`.
- **Stage 2 code:** `swaps.py` on train_v7: count 926, id_contrast 926, mixed_fraction 1,993, dot_clock 2,302,
  decimal_contrast 254 (0-19 gate failures dropped). `name_pass.py` (prompt n1) + `jobs/name.sh`, `name_merge.py`
  (both models agree, PLAIN -> NAME only, disputed rows dropped).
- **00:20 the cluster unreachable** (`login.example.org` does not resolve from the laptop); GPU steps wait.
- **30 Nov 10:02 the cluster back.** Code synced to `$W/rime_fix`; gazetteer (24 of 38 Wikidata lists so far) to `$W/final_v7/gazetteer`.
  Debug smokes 220737 / 220738 (NAME pass Gemma / Qwen, v5dev 50 rows), 220739 (new cells, 30 briefs), 220740 (regression suite
  on B_s4). `jobs/assemble.sh`: NAME merge -> number swaps -> name swaps on the cluster (uploads from the laptop are too slow).
  D14 also takes a NAME read in English right before the number as a brand cue (`Dolo 650`, `Pantop 40`).

- **30 Nov – 1 Dec, retrains.** Span won / lost against B_s4 on the 7 sets (clean val + test, dev-R hold, handwritten, hard, Bhojpuri
  val + test), same code: C1, C2, C2b, C2c (30k steps from MuRIL) all lose on validation and dev-R. Warm starts from B_s4
  (`--init`, lr_enc 2e-5, 8k steps): C2b-warm 29 / 43; C2d-warm (C2 data + `surgery.py` A-C) 37 / 33; C2e-warm (C2d + clock / date
  swaps) 47 / 29 on 4 of 7 sets, suite: hrs_clock 100, number_lang 100, proper nouns held-out 80, products held-out 73, but
  slash_fraction_unit back to baseline (50 / 38: the d/m swaps taught "slash = date"). Blends of B_s4 and C2d-warm
  (`blend.py`, alpha 0.3 / 0.5 / 0.7) lose fewer spans (14 / 7 at 0.3) but give back the new families (proper nouns held-out 20,
  products 0): dropped.
- **1 Dec, C2e-warm losses by cause:** a lone dotted short form read as NAME (Supdt., Vill., Max., छ., Dr. with no name) = 7;
  date shapes (2026-04-23 -> ID, HR 26 EB 9290 -> DATETIME, 11/26 -> SCORE); bib number 4821 -> CARDINAL; reading-language flips
  on Latin dates inside Tamil replies (the prompt's rule 3 reads them by the nearby words; the eval gold reads them in Tamil;
  an open convention question, not fixed by data).
- **1 Dec, data faults found and fixed:** (1) the hrs swaps drew 82% of their rows from Tanglish social chat and Tamil scripture
  (Bible verse numbers `மத்தேயு 7:12` rewritten as `07:12 hrs`) and some sat next to AM / PM (`9:30 hrs PM`): swaps now take
  agent-reply sources only (v5s, v6s, v7g, v7mine, cucom_agent), never the first token, never next to a clock word or after a
  reference word. (2) v6s labels `rule 4:12` / `guide 7:11` as DATETIME in 85 rows (and as ID / CARDINAL in 19): surgery rule D
  drops those rows (147 across the mix). (3) surgery rule B read only DOTTED keys of `short_forms.tsv`, whose keys are mostly
  undotted (`supdt`, `avl`, `vill`): Supdt. was never split from NAME; the undotted `abbr` keys now count (minus ordinary words
  and the `tab` homograph). Rebuilt as `data_c2f` (data_c2d kept as C2d / C2e trained on it).
- **1 Dec, C3 cells** (`cells.C3_CELLS`, Gemma writes, Gemma + Qwen label under v7c, minimal pairs): hrs_clock (24-hour `HH:MM hrs`
  / `HHMM hrs`, never `6:30 hrs`, vs an `h:mm hrs` duration), slash_date (`D/M` + date word vs `a/b kg`), short_forms (39 dotted
  short forms as SHORT vs a title before a person), date_formats (ISO, dd-mm-yy, `Month D, YYYY`, card expiry vs a house number),
  money_formats (Indian grouping with ₹ / Rs. / ரூ. / रु., lakh + thousand, foreign currency vs a large count), phone_id
  (international numbers vs vehicle numbers and bib / roll numbers), run_times (`mm:ss` taken vs a clock time and kmpl / bpm).
  Gen 227628-30 (`gen.sh CELLS=c3:...`, OUTTAG a / b / c).
