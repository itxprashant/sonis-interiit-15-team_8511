# Part 3 eval set: plan

Status 2026-11-03: strategy, catalogues, prompts and scripts are done and dry-run tested (`--fake`). The Gemma run on
The cluster has not been queued yet (§8). Reading policy: `docs/reports/tn_testset_research.md` §4.5. Tags: `docs/components/tags.md`.

## 1. Goal

About **800 replies (400 hi-en, 400 ta-en), each at most 40 words**, built and annotated by **Gemma 4 31B** on the cluster.
The set has two jobs:

- the **test set for the whole Part 3 pipeline**;
- the source of the **50 + 50 mid-term** submission.

Each row carries:

- `text`: the input;
- gold token `tags`/`langs` (14 tags);
- **`facts`**: official amounts, dates, times, IDs, with a typed value, a preferred reading, all accepted readings and
  forbidden readings;
- **`others`**: every other span a voice must put into words (units, ordinals, roman numerals, acronyms,
  abbreviations, codes, symbols), with the same reading fields;
- `names` with native spelling;
- `normalised`: the spoken rewrite;
- `slice`, `split`, `trap` and `flags`.

## 2. Principles

1. **Independent of our system.** No stage sees our tagger's or renderer's output. Nothing is selected by where our model
   fails. The old `mined` slice (tagger vs Gemma disagreements) is gone. Our p3lib parser only *flags* rows for a person;
   it never edits or drops gold. A gold built from our system's hints would inherit its blind spots, and a set mined
   from its errors would be tuned to one checkpoint.
2. **Gemma writes everything; code decides the values.** Every amount, ID, trap surface and abbreviation is sampled or
   catalogued by code and inserted through placeholders. Gemma writes the words around them, then annotates.
3. **Hard cases come from the domain, not from the PS list.** The trap catalogue (§4) is built from what real Indian
   bank, pharmacy, railway, telecom and government text contains. Each trap has one correct reading family.
4. **Seed examples on every Gemma call.**
   - WRITE gets two hand-checked worked examples (brief → reply) and three real style references, rotated per brief.
     The references come from a pool that is never in the eval set (§5).
   - NORMALISE gets two hand-checked worked examples. Both pass our validator, and a test checks that.
5. **Diversity is mechanical, not requested.** It is enforced at three levels (§5).

## 3. Slices (hi-en / ta-en)

| Slice | Rows | Source | Why |
|---|---|---|---|
| `real` | 110 / 100 | Verbatim held-out `gemma_v1` rows (`dev`/`test_*`, never in tagger training). Densest first, with per-source caps. Hashtags and handles are not facts. Off-policy script (Devanagari hi-en, romanised ta-en) is capped at 25 %; actual: 27 / 25 rows | Real noise and real distribution |
| `legacy` | 60 / 50 | Densest of the 500 old LLM-written replies (≥ 2 facts, rare tags weighted up). Markup stripped, all labels redone | PS-format agent replies from another generator |
| `grid` | 100 / 120 | Code-sampled facts in real Indian formats (22 kinds: PNR, PAN, IFSC, Verhoeff-valid Aadhaar, BH-series plates, UPI, ...) × 13 domains × 8 registers; held-out names | Coverage of every official class and format. Real Tamil text has almost no phones or UPI IDs |
| `trap` | 80 / 80 | 28 traps of our own (§4) | Hard but fair cases |
| `abbr` | 50 / 50 | 2–3 rare-but-valid abbreviations per reply from a 112-entry catalogue, plus 1–2 facts | Short forms a TTS must expand. Every catalogue entry is used at least once per pair |

## 4. Traps (`traps.py`) and abbreviations (`abbreviations.py`)

**Traps (28):**

- **Railway:** class, berth and waitlist codes (`WL 23`, `3AC`, `GNWL 45/WL 12`, `S5/72`).
- **Medicine:** prescription dose patterns (`Tab. Dolo 650 1-0-1`, `1-0-0 x 5 days`); vitals and lab values
  (`BP 130/85`, `Hb 10.8 g/dL`, `101.4°F`).
- **Addresses:** `Plot 21/3`, the Hyderabad-style `H.No. 1-2-345`, `PIN 560 034`.
- **Salary:** `12 LPA`, `₹25K/month`, `CTC 8.5 L p.a.`.
- **Codes and references:** USSD and IVR codes (`*123#`, `press 9 then #`); model numbers (`Galaxy S24`,
  `Boeing 737-800`, `Dolo 650`); legal sections (`Section 498A`, `Rule 3(1)(b)`); cricket scores (`245/3`, `87*`);
  versions and IP addresses (`4.2.1`, `192.168.1.1`).
- **Counts and units:** `2 x ₹500` notes; carats and areas (`22K`, `1200 sq.ft`, `2 BHK`); fiscal periods (`Q3 FY25`,
  `AY 2025-26`); roman numerals (`Class XII`, `Ward No. XIV`).
- **Speech patterns:** self-corrections (`₹5,000, sorry, ₹5,500`); a number word next to digits (`do 500 ke note`);
  approximate ranges (`4-5 din`).
- **Scripts:** Devanagari digits in Hinglish (`₹१,२००`); Tamil conventions (`மு.ப 10.30`, `3வது மாடி`).
- **Clocks and contacts:** clock zones and durations (`10:30 IST`, `1:30 hrs`, `1900 hrs`); word-like emails and URLs
  (`help@99acres.com`, `www.uidai.gov.in`); phone extensions and short numbers (`ext. 204`, `112`); approximations
  (`~₹2,000`, `₹2L+`, `<24 hrs`); cheque, DD and MICR numbers with leading zeros.
- **Also:** paise-exact crores, glued forms (`Rs500/-`, `9baje`), weekday schedules (`2nd & 4th Sat`), and 5-fact dense
  replies.

**Abbreviations (112).** Valid but uncommon forms from Indian banking (`w.e.f.`, `p.a.`, `NACH`, `MICR`, `O/s`, `HUF`,
`M/s`, `bps`), government and addresses (`Distt.`, `Teh.`, `S/o`, `Hon'ble`, `Er.`, `H.No.`, `Sl. No.`), medicine
(`Tab.`, `Syp.`, `BD`, `OD`, `HS`, `h/o`, `F/U`), rail (`Jn.`, `GNWL`, `RLWL`, `UB`) and invoices (`Qty.`, `Inv. No.`,
`incl.`), plus Tamil-script forms (`மு.ப.`, `பி.ப.`, `த/பெ`, `க/பெ`, `கி.மீ.`, `தொ.பே.`, `தி.நகர்`). Nine entries
deliberately clash with another meaning, and the reply must make the intended one clear: `c/o` (care of vs complains
of), `w/o` (without vs wife of), `TDS` (tax vs three times a day), `Ph.` (phase vs phone), `Pt.` (patient vs Pandit),
`PF` (platform vs provident fund), `Min.` (minimum vs minutes), `DD`, `Exp.`.

## 5. Seeds and diversity

- **Style references.** 300 hi-en and 82 ta-en real agent-register replies that are not in the eval set:
  - the unselected legacy replies;
  - unselected held-out `cucom`/`setu`/`hinglish_top` rows;
  - CivicDex and MASSIVE-ta rows.

  Tamil news sources are excluded because they are the wrong register. Each WRITE call gets 3 references, seeded per
  brief, so tone rotates across the set.
- **Brief variety.** Each brief gets a speech act from 12 (confirm, warn, apologise, ask to verify, step-by-step,
  explain a charge, offer options, escalate, ...) and an opening from 10 (the fact first, the name, mid-conversation
  "Haan ji,", a question, an apology, a time word, ...). Both cycle evenly per slice and pair. Domain × register cells
  are shuffled; fact kinds are drawn least-used first; lengths vary from 12 to 40 words.
- **Post-write checks** (`run.diversity_problems`). Within a pair, a reply is sent back with the similar text quoted
  (up to 2 rounds) when:
  - more than 2 replies share its first three words (placeholders ignored), or
  - its word trigrams overlap an earlier reply or one of its own style references at Jaccard ≥ 0.4.

  Replies still too similar keep a `low_diversity` note.
- **At assembly.** Rows at Jaccard ≥ 0.5 against another row or any of the 1,960 **training templates** are dropped.
- **Measured.** `stats.md` reports distinct-trigram ratios and the top openers per slice and pair.

## 6. Pipeline (`run.py`, one batch job)

| Stage | Model | What |
|---|---|---|
| `prepare` | – | seeds (real + legacy), briefs (grid + trap + abbr), style pool |
| `write` | Gemma | WRITE with seeds; placeholder, script, length and no-stray-digit checks; one FIX turn; diversity rounds |
| `assemble` | – | dedupe against each other and the training templates; splits |
| `tag` | Gemma | gold token tags with Member B's frozen prompt v3e (read in place on the cluster) |
| `normalise` | Gemma | NORMALISE (JSON mode) → code checks → one FIX turn → parser flags |
| `check` | Gemma + code | (1) code drops readings that break a clear rule (punctuation or symbols read, "ending in", literal `hrs`/`INR`, lakh/crore turned into "hundred thousand"/million, one amount in two languages). (2) Gemma transcribes each reading back to a written value (`heard`) and **code** compares it with the gold. (3) A mismatched ID, phone or amount gets a second, step-by-step transcription (`RECHECK`: one part per spoken group, "3 crore · 25 lakh"), and code joins or sums the parts. A reading is dropped only if both looks disagree with the gold. Gemma's own verdicts are stored, never applied |
| `export` | – | `final.jsonl`, `stats.md`, `review.csv` (human queue), `midterm/{inputs,answers}/` |

**Hard checks** trigger a FIX turn, and the row fails if the check still fails after it:

- every surface is copied exactly from the text;
- every token with a digit or symbol (`₹ $ @ % # * ° ~ ×`, Devanagari digits) is covered by a span;
- each `preferred` reading is in its readings list and appears in `normalised`;
- readings are words only, and `normalised` has no digits or symbols;
- every planted fact and abbreviation is annotated;
- `normalised` follows the script rules.

**Soft flags** send the row to the human queue: the p3lib value disagrees, the preferred reading fails the value test
(`preferred_dropped`), fewer than 3 readings are left, an abbreviation expansion differs from the catalogue,
`no_official_fact`, or a v3e fact token that no gold span covers. Readings our parser cannot map back (Tamil, pairs)
and dropped readings are only `notes`.

All stages run greedy (temperature 0), seed 4, thinking off, on model `google/gemma-4-31B-it` snapshot `3548789…`.
Every call is cached in `$EVAL_SET_OUT/cache.jsonl`, so reruns resume.

## 7. Splits

Assigned per (slice, pair) and seeded:

- `midterm`: 20 % of `legacy`/`grid`/`trap`/`abbr` (about 58 / 60). Pick 50 per pair after the human pass. Never in `test`.
- `dev`: 30 %, plus every real row that came from `gemma_v1` dev.
- `test`: the rest. Frozen.

## 7b. Validation runs (2026-11-03, the cluster debug queue)

Each run builds a sample through every stage with the real Gemma 4 31B; every row was then read by hand.

| Run | Rows | Annotated OK | Needed a repair turn | Flagged | What it found (fixed before the next run) |
|---|---:|---:|---:|---:|---|
| smoke 1 | 0 | – | – | – | vLLM needs `ninja` on PATH |
| smoke 2 | 19 | 19 | – | 18 | clock and currency words split from facts, too few readings, doubled units, titles vs gender |
| smoke 3 | 30 | 29 | – | 22 | the Gemma critic was right only half the time: it now only transcribes, and code compares |
| smoke 4 | 30 | 28 | – | 7 | my money and date comparison bugs (27 of 30 drops false); Tamil words split at vowel signs |
| smoke 5 | 40 | 39 | – | 7 | masked `****`; ID single-digit readings moved to code; samples spread across traps |
| sweep 6 | 78 | 74 | – | 12 | Hindi left in Latin letters, Hindi inside Tamil years, examples copied from trap text |
| sweep 7 | 97 | 94 | 49 | 25 | (same sample as 8) transliteration rule, one amount in one language |
| sweep 8 | 100 | 96 | 28 | 13 | scale synonyms, fiscal years; a parser veto rescued wrong readings, so it was replaced by a step-by-step second look |
| sweep 9 | 100 | 98 | 26 | 10 | all 12 value drops real; Tamil suffix fusion in the rewrite check |
| sweep 10 | 280 | 278 | 53 | 35 | coverage run (~all traps). Then fixed in code and replayed on its outputs: unnamed foreign currency, bare-hour ranges, glued-suffix tag flags (12 false drops and 9 false flags removed); amounts read digit by digit now dropped |

Measured on sweep 10 after the replay, every remaining value drop is a real error in a Gemma-written reading: swapped or
extra digits in Hindi pair readings of IDs, "सवा लाख" for 1.2 lakh, "निन्यानवे सौ" for 9,800, "half past three" for
3:50. Generation runs at about 100 rows per 6 minutes once vLLM is up, so a full 800-row run takes about 50 minutes.

## 8. Run on the cluster

```bash
shared/jobs/sync.sh smoke      # rsync code to $W/rime, then the free debug queue: LIMIT=2 per slice and pair
# read $W/eval_set_out/{final.jsonl,stats.md,review.csv} by hand, fix prompts, then:
shared/jobs/sync.sh full       # standard queue, 1 A100, walltime 3 h (estimate ~1.5 h)
```

The job serves Gemma with the teammate vLLM env, exactly as `gemma_v1` was tagged, with `--max-model-len 16384`. The
client runs in the repo's conda env (stdlib HTTP, plus rapidfuzz for the parser flags). After the run: the human pass
on `review.csv`, then the mid-term pick and name recordings, then freeze `test`. Record the model, prompt hashes and
counts in `docs/LOGBOOK.md`.

**Run 1 (2026-11-04, job 150009, 1 h 11 min):** 1,218 rows -> `eval/data/raw/`; cleaned into `eval/data/clean/`
by `python -m eval.curation.clean` (reviews + patches + rules). Sets, provenance and the review loop: `eval/data/README.md`.

## 9. Decided 2026-11-03 (report §4.5, items 8–10)

- "Eighteen hundred" for `1800` (any four-digit run ending in 00) is accepted.
- `#` inside an ID may be read or left silent; both are accepted. In USSD codes it is dialled, so it is read.
- Off-policy script rows stay in `real`/test, and the results are also reported per script.
