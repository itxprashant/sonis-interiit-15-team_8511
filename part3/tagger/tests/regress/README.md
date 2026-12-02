# Tagger regression suite

**Question.** Did a retrained tagger fix the specific misses of `docs/plans/endterm_tagger_renderer_fixes.md` (Stage 3), do the
fixes carry over to similar cases it was not taught, and is it still right on the contrasts? B_s4 is run first: the suite must
fail on the misses before it can judge a retrain. A family that fails tells us which part of the data mix to change.

**These rows are TEST rows. They are hand-written probes and never enter training** (not as text, not as labels, not as templates).
The data-augmentation code must exclude every row containing a word of `heldout_vocab.json` (they use only held-out vocabulary), and
the contamination filter sees `cases.jsonl` as an eval file: `dataset_generation/data/final_v7/mine.py: eval_guard()` lists its eval
files in one tuple (clean, handwritten, devr and bhojpuri `final.jsonl`, and `tagger/tests/regress/cases.jsonl`; rows have a `text` field, so the 8-gram
filter works as is). `swaps.py`, `name_swaps.py`, `cells.py` and `write.py` read `heldout_vocab.json` too.

The labelling prompts are not clean of this vocabulary: the SYSTEM text of v7a holds `o'clock` and `dozen`, v7b adds `Ingrid`, `Takeshi`,
`Kyoto`, `Amul`, `तोहनी`, `कहवाँ`, v7c adds `⅖ ⅗ ⅘ ⅚`, `km²`, `m³`, and the NAME-pass prompt (`name_pass.py`) lists the brand `Pantop`. Held-out here means no training row holds the word.

## Files

| file | what |
|---|---|
| `build.py` | the rows, written by hand with inline span markup; `python -m tagger.tests.regress.build` writes `cases.jsonl`. Indices come from the markup, so they cannot drift. Edit here, never in the jsonl (a test checks they agree). |
| `cases.jsonl` | 669 rows (ensure_ascii=False, sort_keys=True). Fields: `id, family, kind, pair, text, expect [{i,j,leaf}]`, optional `forbid [{i,j,leaf}]`, `expect_lang [{i,lang}]`, `says`, `not_says`, `lang_actual` |
| `heldout_vocab.json` | every word occurs in fewer than 5 rows of `train_v7` (check: `python -m tagger.tests.regress.build --check-train PATH`; test: `REGRESS_TRAIN=PATH pytest tagger/tests/regress`). Keys `count_nouns, units, time_cues, names, places, brands` (+ `orgs`, `bho_words`, `symbols`, `homographs`, `abbrevs`) |
| `run.py` | runner, report, `--compare` gate |
| `test_regress.py` | pytest, no torch (cases valid, gold passes 100%, all-PLAIN fails targets, gate arithmetic, jsonl = build.py) |
| `job.sh` | The cluster job (not submitted from here) |

## Rows

`text` is whitespace tokens; `expect` lists the key token span(s) with a v7 leaf (`PLAIN` = no span). Other tokens are free. A leaf may be
`A|B` (either is accepted: `CARDINAL|ID` for a product number); anything else on that span fails, so MONEY / MEASURE / PLAIN are forbidden by
omission. `expect_lang` (`[{i, lang}]`, lang `hi|en|ta`) is the language label of token `i`: the suffix of a span label (`B-LETTERS.en` -> en)
or the plain label itself (`HI` / `EN` / `TA`). It is part of the tag check (a wrong language fails the row) and the report has its own `lang %` column.
`forbid` says no token in i..j may carry that leaf (for contrasts whose right class is debatable, such as `rating 4.5`, which only
must not become DATETIME). Bhojpuri rows use pair `hi-en` plus `"lang_actual": "bho"`. `says` / `not_says` are case-insensitive substrings the
end-to-end spoken output must / must not contain (no transliterator in the dry run: Roman words stay Roman).

| family | the miss (plan #) | target | contrast | held-out |
|---|---|---|---|---|
| `mixed_fraction` | 1 | `3 1/2`, `1 1/2 roti` one FRACTION; with a unit one MEASURE (`2 3/4 ghante`) | `3, 1/2`, `1/2`, `3/4 hissa`, `8/10 marks`, date `3/4 ko` | units दर्जन, एकड़, quintal, बीघा, tbsp, चम्मच, ஏக்கர், டம்ளர் |
| `count_vs_id` | 2 | 4-5 digits before लोग, लोगन, जाना, people, members, students, votes, பேர், மக்கள் and after कुल / total: CARDINAL | order / OTP / PIN / booking / ticket / ref numbers: ID; years: DATETIME | count nouns किसान, यात्री, दर्शक, farmers, passengers, patients, voters, விவசாயிகள், பயணிகள் ... |
| `slash_fraction_unit` | 3 | `1/4 कप`, `2/3 cup`, `1/2 litre`, `3/4 கப்`: MEASURE (says चौथाई, never "एक चार") | SCORE `8/10`, dates `12/05`, `1/4 hissa` | units चम्मच, कटोरी, गिलास, tsp, glass, bowl, ஸ்பூன், டம்ளர் |
| `bare_clock` | 4 | `2.45 बजे`, `9.30 am`, `शाम 6.15`, `காலை 7.45 மணி`: DATETIME | `2.45 kg`, `₹2.45`, `rating 4.5`, `2.45 lakh`, `7.85 percent` | cues दोपहर, रात, तड़के, pm, hrs, மதியம், இரவு, அதிகாலை |
| `bho_and` | 5 | Bhojpuri `आ` between two quantities is PLAIN, never inside a RANGE | real ranges `7 से 26`, `10-12`, `5 to 7` | units क्विंटल, बीघा, कट्ठा, दर्जन, एकड़ ... |
| `bho_words_not_name` | 6 | रउआ, रउरा, आजु, काल्हु, हमनी, ओकर ...: PLAIN | real person names in Bhojpuri / Hindi: NAME | words तोहनी, राउर, कहवाँ ...; names भोलानाथ, फुलमतिया, बैजनाथ |
| `proper_nouns` | 9 | NAME = any proper noun: people of many nationalities, places, organisations, brands, works | `abhi`, `khushi`, `aaj`, `asha` (hope), `apple` the fruit, `shell`: PLAIN | names Ingrid, Takeshi, Debjani ...; places Kyoto, Lagos, Dibrugarh ...; brands Tanishq, Amul ...; orgs ISRO, IRCTC |
| `product_model` | 9 / D14 | prompt v7c: brand / series words NAME, the model number CARDINAL (digits only: `iPhone 15`, `Dolo 650`, `Pan 40`) or ID (letters glued: `Galaxy S24`, `A320neo`), either accepted; `13 Pro+` = number + NAME word; never MONEY / MEASURE / PLAIN; says "iPhone fifteen" | a unit or currency word decides: `Crocin 500 mg` = NAME + MEASURE 500 mg, `₹500` / `500 rupees` MONEY, `15 iPhones`, `Dolo 650 ki 10 tablets` | brands Tecno, Itel, Micromax, Azithral, Pantop, Ecosprin, Shelcal, Limcee, Zifi, Taxim, Cetzine, Dolopar |
| `homograph_lang` | homograph audit | a Hindi / Tamil word spelled like an English one (`tab`, `to`, `the`, `do`, `main`, `hi`, `is`, `pass`, `door`, `than`, `ipo`, ...): PLAIN and `expect_lang` hi / ta (`tab` must not become SHORT "tablet") | the English word in an English sentence: `expect_lang en` (leaf free: `IPO` may be LETTERS) | mud, lad, nag (rare in train_v7, not among the targets; a Hindi and an English row each; no Tamil form is rare enough) |
| `unicode_math` | symbols | vulgar fractions `½ ¼ ¾ ⅓ ⅔ ⅛ ⅜ ⅝ ⅞ ⅕ ⅙` FRACTION (MEASURE with a unit), glued mixed `2½ 1⅓` (FRACTION / MEASURE), fraction slash `3⁄4`, superscript units `ft² m² cm³` and degrees `101°F 37°C` MEASURE, signs `≥ ≤ ≠ ≈ ± ÷ ×` (below) | arrows `→`, `Nike × Dior`, plain dates / scores / money / counts | fractions `⅐ ⅑ ⅖ ⅗ ⅘ ⅚`, units `km² mm³ m³ ℃ ℉`, signs `⩾ ⩽ ∓` |
| `dotted_short` | C2b guard | (contrast-only, plus held-out) dotted abbreviations are SHORT spans: `Jn. Wt. Vill. Nr. Max. Min. Dt. Govt. Dept. Approx. Qty. Bal. Tel. Ht. Dist. Teh.` in Hindi / Tamil sentences | | `Addr. Mfg. Prop. Qtr. Hqrs. Cmpd.` |
| `title_in_name` | C2b guard | `St.` `Dr.`(Drive) `Mt.` `Ft.` inside a place / institution name is a SHORT span before the NAME words (`St. Xavier's College`, `Palm Grove Dr.`); `Dr.` before a person is TITLE | | `Ave. Blk. Apt.` |
| `hrs_clock` | C2b guard | (contrast-only) `16:30 hrs`, `1400 hrs` one DATETIME span, language en | durations `2:30 ghante`, `2 hrs` MEASURE; `1:30 hrs lagega` not DATETIME | |
| `number_lang` | C2b guard | (contrast-only) reading language of number facts by `dataset_generation/data/final_v7/lang_rule.py` (`expect_lang` on the span's first token: ordinal `20वां` hi, English-heavy `3rd` en, years, `9 to 16 Dec`, `05.08.2026`); `3/8` with se / tak / ko is DATETIME, not FRACTION | | |
| `control` | collateral | (contrast only, 40 rows) money, phone, email, dates, clock, counts, measures, score, ID, LETTERS, ordinals, plain, names | | |

The four C2b-guard families (`dotted_short`, `title_in_name`, `hrs_clock`, `number_lang`) are written fresh (no eval rows) to guard behaviours B_s4 reads right; they have
no target kind (`run.CONTRAST_ONLY`), so the gate holds them at baseline - 2. `[[LEAF@hi tok]]` in build.py = span plus `expect_lang` on its first token.
`unicode_math` signs: spaced (`≥ 18`) the sign is its own PLAIN token and the number keeps its class (`≤ ₹5,000` MONEY, `± 2 kg` MEASURE,
`≈ 7%` CARDINAL or MEASURE); glued (`≥18`, `≤₹5,000`, `≠0`, `±2 kg`) sign and number are one whitespace token and that token carries the number's class. `says`
only where the reading is settled (½ ¼ ¾ ⅔, `°C`, glued `±2`); every non-contrast row has `not_says` = its raw symbols (a symbol must not reach the voice: `≈`,
spaced `±`, `⩾ ⩽ ∓` and `mm³` still do, product_model-t14 is a Tamil reading gap).
Counts per family x kind are in `report.md` (`python -m tagger.tests.regress.run --tagger gold`): 26-74 rows per family (target 266, contrast 187, held-out 119).
A "NAME = any proper noun" family (`proper_nouns`, brand words in `product_model`) fails on B_s4 by design (it was trained with NAME = person only).
`bho_words_not_name` and `homograph_lang` targets (every word native) and three `bho_and` rows pass for an all-PLAIN tagger by construction; the contrast rows catch that.
Rows marked in the `says` table that need the planner (`Dolo 650` -> "Dolo six fifty", D14 knows a brand list) can fail on the renderer side even with gold tags: that is a renderer gap, not a tagger one.

## Run

```
python -m tagger.tests.regress.run --tagger <ckpt_N.pt | run dir> [--out DIR] [--frontend] [--compare base/results.jsonl]
python -m tagger.tests.regress.run --results new/results.jsonl --compare base/results.jsonl       # gate two finished runs
python -m tagger.tests.regress.run --tagger gold --frontend     # dry: the expected labels (all tag checks pass), no torch
python -m tagger.tests.regress.run --tagger plain               # dry: no spans (targets fail)
pytest tagger/tests/regress                                      # no torch
submit -v TAG=B_s4 tagger/tests/regress/job.sh                    # The cluster: -> $W/regress/B_s4/ (baseline first)
submit -v TAGGER=$W/final_v7/runs/<run>/ckpt_30000.pt,TAG=<run> tagger/tests/regress/job.sh
```

Loading follows the bench (`eval/runner/prep.py`) for `.pt` -> `V7Tagger` and an m_ind folder (meta.json variant `v6_*`) -> `MindTagger`. The runner adds a run folder with `ckpt_<step>.pt` -> the best v5dev macro-F1 step in
`train_log.txt` (pick.sh rule), and sends any other folder to `MurilTagger` (V1/V2, a reference only); the bench exits on such a folder. `--frontend` wraps the same tagger in
`SpanFrontend` (planner + renderer, sanitizer on, IndicXlit from `$XLIT_DIR` and the E4B fallback from `$FB_LLM` when set).
`--results` re-judges the saved labels / outputs against the current `cases.jsonl` (rows matched by text + pair), so results from before a row change still count
where the text is unchanged; rows with no saved result need a fresh run, and a family x kind with any such row is left out of the gate (`--allow-partial`: compare it on the rows both runs have).
`report.md` has a table per family x kind (n, tags pass %, e2e n and pass %) plus every failing row; `results.jsonl` has per row the labels, the
spoken output and the pass flags.

## Gate (the plan's retrain gate, on the tag checks; e2e is reported next to it)

Per family: **target** and **held-out** >= `need(b)` where `b` is the baseline (B_s4) %: `need = 90` if `b >= 90`, else `max(90, (b + 100) / 2)`, i.e. reach 90
and close at least half the remaining gap (90 for `b <= 80`, 92 for 84, 94.5 for 89; never above 95, so it is always reachable, and a baseline just under 90 must still
improve). The earlier "baseline + 30" could exceed 100. **Contrast** >= baseline - 2 points (`control` is a contrast set). `--compare` prints the table with deltas and `GATE: PASS|FAIL`. The other gate items (v5dev non-NAME macro-F1,
dev-R spans@e2e facts, Bhojpuri and clean validation) are the bench's, not this suite's. A failing family: change the mix for it (more swaps or cells,
or drop the rows that teach the opposite), retrain, rerun. Do not tune on these rows.
