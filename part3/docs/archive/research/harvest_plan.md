# Harvest plan: tagging carriers

What we pull, how we sample it, and the numbers. Companion to [`code-mixed-text-sources.md`](../../research/literature/code-mixed-text-sources.md).

**Target.** One pool of **40,000** sentences (≤40 words), each with **coarse tags** so train / val / test can be carved later by stratified sampling. No split in this harvest. We do not train on Proteno / NeMo / Svara / the handwritten scorer overlay; those stay the frozen scorer eval.

On top of that: a **50,000** unlabelled mix pool for token `lang` only (not in the 40k, not split into val/test).

**Why 40k.** The old 12k plan cannot fill val and test without emptying rare classes (SCORE, ROMAN, each IDENTIFIER kind, Bhojpuri ordinals). A 80/10/10 cut of 40k is 32k / 4k / 4k. That leaves ~20+ val and ~20+ test rows in a class that has a 200-span floor. 12k would have given ~8.

Published sizes are from papers/Hub cards. “Keep after filter” is an estimate until we run the regex. “Take” is the commit.

---

## Filters (every source)

Keep a sentence only if **all** hold:

1. Word count in **5–40** (PS Part 3 cap).
2. At least one of: a digit, `₹`/`Rs`/`INR`/`USD`/`$`, `@`, a clock `:`, a slash date, a Latin↔native script mix, or a known ID shape (`+91`, `[A-Z]{5}\d{4}[A-Z]`, `@ok`, `PNR`, `UPI`, `IFSC`).
3. Not a duplicate of another kept row (normalized Unicode, then hash).
4. Not from `nemo_*`, `svara`, `proteno_*`, `handwritten`.

Then sample inside strata. Do not take the first *k* rows. Seeded shuffle, same idea as `frontend_pipeline/data/scorer_val/sample.py` (`random.Random(4)`). Cap any one source at its Take column so CuCom does not eat Tamil.

---

## Tags written on every harvested row

These tags exist so a later split can be stratified. They are **not** the final semiotic gold. Gold `class` / `lang` / `style` / `kind` come from WFST + 12B + human on the hard slice, after harvest.

```json
{
  "id": "cucom/hi-en/0001842",
  "text": "...",
  "source": "cucom",
  "licence": "check-repo",
  "slice": "hi-en",
  "script": "latin",
  "matrix_lang": "hi",
  "nsw_buckets": ["money", "time"],
  "coarse_classes": ["MONEY", "TIME"],
  "has_inject": false,
  "n_words": 18
}
```

| Field | Values | Used later as |
|---|---|---|
| `slice` | `en`, `hi`, `ta`, `bho`, `hi-en`, `ta-en` | language-pair stratum |
| `script` | `latin`, `deva`, `tamil`, `mixed-deva-latin`, `mixed-tamil-latin` | PS script policy |
| `matrix_lang` | `en`, `hi`, `ta`, `bho` | LID stratum |
| `nsw_buckets` | `money`, `date`, `time`, `year`, `phone`, `id`, `electronic`, `letters`, `measure`, `ordinal`, `range`, `score`, `name`, `mix-only` | **primary** = first in this list that matches |
| `coarse_classes` | subset of the 21 `Semiotic` names, from regex/WFST only | class stratum for the split |
| `has_inject` | bool | so val/test can cap synthetic IDs |

**Primary stratum for the future split:**

```
(slice, script, primary_nsw_bucket)
```

That is 6 slices × 5 scripts × 14 buckets in theory, ~40 cells that actually fill. Require **≥80 rows per filled cell** in the 40k so a 10% val and 10% test still have **≥8** each. Rare classes that miss 80 get template inject, not a scrape.

Do **not** split until the 40k is tagged with `coarse_classes`. Splitting on `source` alone will put all UPI handles in train.

---

## Pool shape (40,000)

| Slice | Script | Take | Share |
|---|---|---|---|
| hi–en | latin / Hinglish | 10,000 | 25.0% |
| hi–en | mixed-deva-latin | 5,000 | 12.5% |
| ta–en | mixed-tamil-latin (PS script) | 9,000 | 22.5% |
| ta–en | latin Tanglish | 2,500 | 6.3% |
| en | latin | 4,000 | 10.0% |
| bho | deva (± mix) | 5,500 | 13.8% |
| names / gov (hi, ta) | native | 4,000 | 10.0% |
| **Total** | | **40,000** | 100% |

### Language % (40k tagged pool)

Exclusive slice (one label per sentence). names/gov is split into monolingual `hi` (2,500) and `ta` (1,500).

| Language / pair | n | Exclusive % |
|---|---|---|
| hi–en | 15,000 | **37.5%** |
| ta–en | 11,500 | **28.75%** |
| bho | 5,500 | **13.75%** |
| en | 4,000 | **10.0%** |
| hi (mono names/gov) | 2,500 | **6.25%** |
| ta (mono names/gov) | 1,500 | **3.75%** |

Coverage (a mixed sentence counts for every language it contains). English is in every hi–en and ta–en row; Hindi is in every hi–en row plus hi names; Tamil in every ta–en row plus ta names.

| Language | Sentences that contain it | Coverage % |
|---|---|---|
| en | 15,000 + 11,500 + 4,000 = 30,500 | **76.25%** |
| hi | 15,000 + 2,500 = 17,500 | **43.75%** |
| ta | 11,500 + 1,500 = 13,000 | **32.50%** |
| bho | 5,500 | **13.75%** |

LID-only 50k is extra and does not change these percentages. Actual counts after harvest are in `dataset_generation/data/tagging_pool/stats.json` (seed `4`).

Bhojpuri stays ~14% even though Part 3 does not score it: the tagger is shared, public mix is tiny, and val/test need their own bho cells.

Indian IDs are almost absent in public text. **2,000** of the 40k are template-injected (closed inventory). Counted inside the slice rows, not extra. Cap inject at 25% of any `id`/`phone`/`money` cell so val/test are not all synthetic.

---

## Source by source

### A. Agent register

| Source | Published pool | After filters (est.) | Take | Why this count |
|---|---|---|---|---|
| **CuCom** banking/insurance | 9,858 dialogues, **136,642** turns, 4 text types (hi Deva, Hinglish, roman hi, en) | ~68k assistant turns → ~20k at ≤40 words → ~6–8k with a digit/`₹` | **6,000** (2,000 Hinglish, 1,600 Deva, 1,400 roman hi, 1,000 en) | Near the NSW ceiling of the dump. Four scripts must each survive a later 10% val/test cut. Drop the 6,000-en ecommerce split |
| **MASSIVE 1.1** `en-US`, `hi-IN`, `ta-IN` | **19,521** × 3 = **58,563**. 18 domains, 55 slots | Slot domains calendar/alarm/datetime/email/transport/lists/cooking/iot ~35–45% → **7–9k**/locale | **9,000** (3,000 × 3) | Parallel slots give DATE/TIME/MEASURE in all three langs. 3k/locale leaves ~300 val + 300 test after an 80/10/10. No UPI/PNR |
| **IndicCMix** `hi`, `ta` | **104,800** English seeds. hi+ta `native_script_codemixed` + `romanized_casual` | Digit seeds plus **inject** into seeds that lack NSWs | **8,000** native-script mix (4,000 hi + 4,000 ta) and **1,500** roman casual (750 hi + 750 ta) | Only large PS-shaped Tamil (Tamil + Latin English). 4k ta mix → ~400 val. Skip `full_native_script`. Ignore audio |
| **SETU** | **6,000** (4,800/600/600). 1,348 template families | ~4k with ID/amount; drop spam/OOD ~700 | **3,000** from the 4,800 train split only | Hold SETU’s own 600+600 out — different generator split, not our val. 3k is ~2 rows/family; more than that is paraphrase |
| **CivicDex** | **~100–200** | all ≤40 words | **all (~150)** | Only Tamil civic/gov. Too small to sample |

Subtotal A: **27,650**.

### B. Real mix (`lang`, suffixes)

| Source | Published pool | After filters (est.) | Take | Why |
|---|---|---|---|---|
| **COMI-LINGUA** | **181,463**. Token LID, POS, NER DATE, mixed script | Digit / NER-DATE / mixed script → tens of k | **5,000** (prefer DATE or digit) | Mixed-script hi–en gold. 5k → ~500 val. Retag DATE to our class. CC BY 4.0 |
| **DravidianCodeMix ta–en** | **~44,000** YouTube | Digit or Tamil+Latin, drop offensive → ~8–12k | **3,000** | Real ta–en. 3k is a quarter of the clean yield, enough for val/test without making the pool fan comments |
| **MUCS OpenSLR 104** hi–en text | **89.86 h** train + **5.18 h** test | A few thousand sentences with a digit or English-in-Hindi | **1,200** from the **train** tar only | Real spoken switch. Do not touch the MUCS test tar — if we ever score ASR it must stay unseen |
| **L3Cube-HingCorpus** | **52.93M** Twitter, Roman | Digit/CMI filter still millions | **2,000** in the 40k; **20,000** in the LID pool | 2k tagged is enough roman-Hindi diversity. The rest is LID only |

Subtotal B: **11,200**.

### C. Names, gov, Bhojpuri

| Source | Published pool | After filters (est.) | Take | Why |
|---|---|---|---|---|
| **HiNER-original** | 76,025 / 10,861 / 21,722. NUMEX **~24k**, TIMEX **~18k** | NUMEX or TIMEX, ≤40 words | **1,500** from **train** only | Gov amounts/dates. Leave HiNER val/test untouched |
| **Naamapadam** `hi`, `ta` | hi **985,787** / ta **497,882** train | PERSON/ORG, ≤40 words | **2,000** (1,000 hi + 1,000 ta) from **train** only | Names for PLAIN+`lang`. Skip their 49-row ta test |
| **BHLTR / LoResMT 2019** | **28,999** train + 500 + 250 en–bho; **78,999** mono bho | All bho with a digit; sample the rest; inject numbers into short rows | **2,500** from **train** pairs + mono. Do not take the 500+250 LoResMT splits | Cleanest bho. CC BY-NC-SA. English side is the inject seed |
| **Codemixed_BHO_HI_ENG** | **~15,000** | Quality pass on 400 rows, then digit/Latin filter | **1,500** if pass rate ≥70%; else this quota moves to BHLTR+inject | Only bho mix dump |
| **Vaani bho transcripts** | **~490 h** audio, **~27 h** text | Digit or Latin, LID = bho not Hindi | **800** | Spontaneous. Expect Hindi leakage |
| **UD_Bhojpuri-BHTB** | **357** / 6,664 tokens | all ≤40 words | **300** | `agreement` morphology. Take almost all |

Subtotal C: **8,600**.

A+B+C = **47,450** before clip. Drop easiest PLAIN-heavy MASSIVE/CuCom rows until **40,000**, keeping the per-cell floor of 80.

**Template inject (inside the 40k):** **2,000** carriers get one closed-inventory span: `rahul@okicici`, `PNR 1995`, `MH12AB1234`, `ABCDE1234F`, `+91 98765 43210`, `PIN 800001`, `SBIN0001234`, `6E 234`, `₹2.5 cr`, `4:30`, `156/3`, `2019-2024`. Quota by kind (200 each for the eight IDENTIFIER kinds; 100 each for MONEY quarter, TIME quarter, SCORE, RANGE). Prefer ta and bho carriers that have no ID yet.

---

## Coarse tagger (run on all 40k, before any split)

This is the tagging that makes stratified sampling possible. It is cheap and deterministic.

1. **Regex / Kenpath-WFST** propose spans and a `coarse_class` (the `FOREIGN` map in `shared/semiotic.py`). Illegal styles are dropped, not guessed.
2. **`nsw_buckets`** from those classes (MONEY→money, DATE→date, IDENTIFIER→id, …). A row may have several; `primary_nsw_bucket` is the first in the priority list above.
3. **`slice` / `script` / `matrix_lang`** from source metadata + Unicode script runs (Devanagari / Tamil / Latin).
4. Schema check: `surface == text[start:end]`, no overlap. Failures stay in the pool with `coarse_classes=[]` and `nsw_buckets=["mix-only"]` — still usable as mix-only stratum.
5. Optional later: 12B fills `lang` / `style` / `kind` on rows whose coarse class is MONEY, DATE, TIME, IDENTIFIER, TELEPHONE. Not required to split.

Human gold stays **1,000** hard rows (slash date vs fraction, year vs PNR, Tamil suffix, brand vs fruit, Bhojpuri ordinal), drawn **after** the train/val/test split from val+test only, so we do not burn gold on train.

---

## Split (`python -m dataset_generation.data.harvest split`)

Stratified on `(slice, script, primary_nsw_bucket)`, seed 4. Cells with fewer than 20 rows go train-only. Inject rows are at most half of a cell’s val+test.

| Split | Fraction | Path |
|---|---|---|
| train | remainder (~85%) | `dataset_generation/data/tagging_pool/train.jsonl` |
| val | 5% | `dataset_generation/data/tagging_pool/val.jsonl` |
| test | 10% | `dataset_generation/data/tagging_pool/test.jsonl` |

Code-mixed slices also sit in `dataset_generation/data/tagging_pool/by_slice/hi-en.jsonl` and `ta-en.jsonl` (each row has `split`). Do not reuse this test as the Inter-IIT scorer val (`frontend_pipeline/data/scorer_val/val.jsonl`).

---

## Out of this harvest

| Source | Pool | Decision |
|---|---|---|
| Proteno, NeMo, Svara, handwritten seed | scorer | Frozen eval. Never here |
| SETU val/test 600+600 | 1,200 | Leave in SETU; we already take 3k from train |
| MASSIVE / HiNER / Naamapadam / LoResMT / MUCS official test splits | — | Do not harvest. Our test is a slice of *our* 40k |
| Tanglish-Corpus-185k | 185,973 Latin-only | LID pool **5,000** only. Wrong PS Tamil script |
| Tanglish Conversational SFT | 11,906 | Skip (CivicDex + IndicCMix cover Tamil mix) |
| IndicCMix other 9 langs | ~900k | Skip |
| HASOC / TRAC | tens of k | Skip (hostile) |
| SentiMix | ~20k | LID pool **3,000** |
| ICON / LinCE / GLUECoS | 7.4k | Fallback if COMI-LINGUA fails |
| CMEE-IL | tweet NER | Add if AU-KBC sends files; not required |
| MultiATIS++ | ~5.9k | Skip (LDC) |
| IIT Bombay gov websites | ~117k pairs | Add **800** only if PIN/scheme cells still <80 after inject |
| FutureBee, DigiSaathi, CallAgent 8 | — | Skip |
| Google TN | 403 | Unreachable |
| Kathbath / FLEURS / SYSPIN | read speech | Skip |
| RESPIN bho finance | 10k+ h | Add if Vaani+BHLTR digit yield <1,500 |
| Dakshina / Aksharantar | 26M pairs | Tools: Tanglish → Tamil script |
| blue-machines | 1.97M | LID pool **8,000** (hi+ta) |

---

## Unlabelled `lang` pool (50,000)

Not in the 40k. Not a val/test source.

| Source | Take |
|---|---|
| L3Cube-HingCorpus (digit or CMI) | 20,000 |
| blue-machines hi+ta | 8,000 |
| COMI-LINGUA remainder | 6,000 |
| DravidianCodeMix remainder | 4,000 |
| Tanglish-185k | 5,000 |
| IndicCMix romanized_casual hi/ta remainder | 3,000 |
| SentiMix Hinglish | 3,000 |
| MUCS train remainder | 1,000 |
| **Total** | **50,000** |

---

## Class floors on the 40k (spans)

Public text will not hit every class. Floors are what val/test need, scaled from the old 12k plan × ~3.

| Class | How | Floor (spans) | Implies ~val/test if 10% |
|---|---|---|---|
| MONEY | CuCom, SETU, inject | 2,400 | 240 / 240 |
| DATE | MASSIVE, HiNER TIMEX, COMI DATE | 1,800 | 180 / 180 |
| TIME | MASSIVE, inject | 1,500 | 150 / 150 |
| YEAR | MASSIVE, inject | 750 | 75 / 75 |
| TELEPHONE | inject + SETU | 750 | 75 / 75 |
| IDENTIFIER per kind (8) | inject | **200 each** = 1,600 | 20 / 20 each |
| ELECTRONIC | SETU, MASSIVE email | 600 | 60 / 60 |
| CARDINAL | MASSIVE, HiNER NUMEX | 2,400 | 240 / 240 |
| DECIMAL / FRACTION / MEASURE | MASSIVE, CuCom | 900 / 450 / 600 | 90 / 45 / 60 |
| LETTERS / ABBREVIATION | PNR/OTP, डॉ./திரு. | 600 / 450 | 60 / 45 |
| ORDINAL | hi/bho suffixes, Tamil `ஆம்` | 600 | 60 / 60 |
| RANGE / SCORE / ROMAN | inject | 250 / 250 / 250 | 25 / 25 / 25 |
| DIGIT | OTP, PNR digits | 750 | 75 / 75 |
| PLAIN (brand/name/suffix) | Naamapadam, CivicDex, Apple/Paytm | 1,800 | 180 / 180 |

If a floor is missed after dump+inject, add templates. Do not scrape more Twitter.

---

## Sampling procedure

Seed is **4**, the same family as `frontend_pipeline/data/scorer_val/sample.py` `SAMPLE_SEED`. Run `PYTHONPATH=. python -m dataset_generation.data.harvest`. Each source has its own RNG (`sha256("4|harvest|…")`), so adding a dump later does not reshuffle the others. Output: `dataset_generation/data/tagging_pool/pool.jsonl` (tagged carriers), `dataset_generation/data/tagging_pool/lid.jsonl` (unlabelled `lang` pool), `dataset_generation/data/tagging_pool/manifest.json` (SHA-256), `dataset_generation/data/tagging_pool/stats.json` (language %). No train/val/test split in this harvest.

1. Download A, then B, then C. SHA-256 in `dataset_generation/data/tagging_pool/manifest.json`.
2. Sentence-split. Apply the four filters. Write `candidates.jsonl`.
3. Run the coarse tagger. Fill `slice`, `script`, `nsw_buckets`, `coarse_classes`.
4. Bucket by `(slice, script, primary_nsw_bucket)`. Take `min(available, quota)` with `random.Random(4)`.
5. Inject 2,000 IDs into ta/bho cells that lack `id`/`phone`/`money`.
6. Cap each source at Take. Clip the union to **40,000**, dropping mix-only rows first, never dropping a cell below 80.
7. **Stop.** Do not emit train.jsonl / val.jsonl / test.jsonl until the coarse tags are on disk and the per-cell histogram is checked.
8. Human 1,000: only after the split, from val+test, ambiguous buckets only.

---

## Cost sketch

- Download: CuCom + MASSIVE 3 locales + IndicCMix hi/ta + SETU + COMI-LINGUA + L3Cube sample. IndicCMix and Vaani are gated.
- Coarse tag 40k: CPU regex/WFST, minutes to an hour.
- Optional 12B fill on ~15k MONEY/DATE/TIME/ID rows: one GPU, a few hours.
- Human: **1,000** × ~2 min ≈ 33 hours, after split.

If WFST+schema reject >30% of a source, drop that source’s quota rather than filling with untagged mix-only.
