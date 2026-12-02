# Part 3 test set: datasets, synthesis and scoring

Date: 2026-11-02. Author: research pass for the Part 3 frontend (`member_a/tagger-wfst`).

**Question.** We need a code-mixed (Hinglish in Latin script, Tamil–English in Tamil script plus Latin English) text
normalisation test set. Each amount, date, time and ID needs **every** reading that Appendix B accepts, and names need
reference audio. It has two jobs: the mid-term `test_set.zip` (50 + 50 replies) and the main internal benchmark for the
whole Part 3 pipeline (tagger, transliteration, verbaliser, TTS). Does such a dataset exist? If not, how do we build
one, and how should we score against it?

**Short answer.** (§3.3 adds lessons from `wfst_bert_rerank_report.pdf`: the current metric is saturated at 99.3 %,
the old "handwritten" eval (now obsolete) was written by LLM agents, and training on templates inflates scores by ~16 points. These lead
to a human-written slice and a gold grammar kept separate from the system grammar.)

1. **No public dataset meets the requirement.** Nothing public is code-mixed *and* written→spoken *and* multi-reference.
   Monolingual Indic TN gold exists (NeMo hi, Proteno ta, Svara hi, a few ITN fixtures) and is already in
   `frontend_pipeline/data/scorer_val/`. All of it is single-reference, and none of it is agent text (§2).
2. **The gold must be an acceptor, not a list.** Appendix B readings multiply. A 10-digit phone number has about
   **25,000** accepted readings in one language pair (§3.2). A list can only ever be a sample. We should store a
   **typed value** for each fact and compile the Appendix B policy into a **pynini acceptor** per fact. The acceptor is
   the truth. Lists are a bounded export from it for the mid-term `answers/` folder.
3. **Build it fact-first.** Sample the facts from a coverage grid. Have an open LLM write the reply *around*
   placeholders. Insert surface forms with code. Validate mechanically. Then have people verify a stratified sample
   and record the names (§4).
4. **Headline score = the official rule, run by machine.** A fact is correct iff the output span is **in the
   acceptor**, after normalising script, spelling, spacing and punctuation. Next to it we report a **value-level
   F1** (parse the output back to a value: is the meaning intact, and did the system invent facts?) and an
   **error taxonomy**. Edit distance to the nearest reading is useful for **diagnosis and as a training reward**, but
   it should not be blended into the ranking score. Listeners give no partial credit, and a one-digit miss has a tiny
   edit distance but scores zero (§5).

---

## 1. What the set has to satisfy

From `docs/reference/ps.md` §4.6, Appendix B and §6:

| Requirement | Source | Consequence for the set |
|---|---|---|
| ≤ 40 words, realistic agent reply, domain such as banking, healthcare, travel, government | §4.6 mid-term | Agent register, not social media. Length cap enforced by the validator |
| hi-en in **Latin** script; ta-en in **Tamil script + Latin English** | §4.6 | Two different input distributions. Tamil–English carries `meeting-ல` suffixes |
| ≥ 1 amount, date, time, ID or name per reply | §4.6 | Every row has a fact |
| **All** accepted readings for every amount, date, time, ID | §4.6, App. B | Multi-reference. Combinatorial for IDs (§3.2) |
| Name → reference recording + Appendix D consent | §4.6 | Audio collection is a separate track. Text gold for a name is the native-script spelling plus the clip |
| `inputs/` vs `answers/`; the system must not need `answers/` | §6.2 | Raw text in `inputs/`; spans, values, readings, clips in `answers/` |
| Listener writes words heard. Correct iff same words, same order as an accepted reading. Script, spelling, spacing, punctuation ignored. Unlisted readings that follow App. B count | §4.6 scoring | Our matcher must be script-blind and spelling-tolerant, and it must accept *policy-valid* readings, not only listed ones |
| Mixed-language reading: right language, same person, natural (all three) | §4.6 | Non-fact words need a per-word language label (the `the` → थे homographs), so the set also tests LID and transliteration |
| Pooled across teams; the seed picks 25 per pair from **other teams'** replies | §6.1 | Our model is scored on other teams' writing. The internal set must be **more varied than ours**, or we overfit to our own style |
| Mid-term test sets are quality-scored (5 pts) | §6.1, §8.1 | Good coverage and correct reading lists are points in their own right |

So the internal benchmark is a **superset** of the mid-term deliverable. It uses the same schema, with more rows, more
formats, adversarial slices and acceptor gold.

---

## 2. Existing datasets

Survey done 2026-11-02 (web search plus our earlier notes in `docs/research/literature/text_normalization.md` and
`code-mixed-text-sources.md`). Items marked *(unverified)* could not be confirmed: the dataset is gated, or we only
saw a snippet.

### 2.1 Verdict

**Nothing public is code-mixed + written→spoken + multi-reference for Hindi or Tamil.** The closest pieces:

- **Written→spoken, monolingual, single reference:** NeMo hi/en TN tests, Proteno (Tamil, ~30k sentences), Svara
  (Hindi, ~1.7k). These are already ingested in `scorer_val`.
- **Multi-reference methodology, but not Indic:** Qwen-Audio-3.0-TTS eval (zh/en, 1,375 cases, human-written lists
  of acceptable verbalisations, binary judge per span; data not released), gradium tts-hard-sentences (5 European
  languages, "no single correct verbalisation", text only), the Async TTS pronunciation benchmark (rulebooks of
  acceptable and unacceptable renderings per category).
- **Code-mixed, but not TN:** hinglishNorm (spelling normalisation), Hinglish-TOP / CST5, COMI-LINGUA, IndicCMix,
  DravidianCodeMix. These are carriers, not gold.

So we **build** the set (§4). Public sets serve as (a) monolingual sanity slices, which we already have, (b)
lexicons of colloquial readings, and (c) category checklists.

### 2.2 What is new and worth using

| Item | Langs, size, licence | Gold? | Use |
|---|---|---|---|
| **NeMo `hi_en` ITN tests** (added to NeMo-text-processing 2026-06) — `tests/nemo_text_processing/hi_en/data_inverse_text_normalization` | hi + en, 14 class files, ~450 lines (money 41, cardinal 61, fraction 39, time 29, telephone 39, date 37), Apache-2.0 | spoken~written, 1:1, a few mixed lines ("दस jan") | **Harvest the colloquial Hindi readings** (ढाई सौ, सवा चार बजे, पौने पाँच, पाव) into the acceptor lexicon. Flip to TN to get a small hi money/time/fraction check |
| **Kenpath issue #4** "Tamil TN errors: what we get vs what we want" | ta, 55 cases (~51 complete), Apache-2.0 repo | Expected spoken form, a few alternatives | **Tamil hard-case checklist**: sandhi (நூற்றொன்று), case endings on numbers (2024ல் → …இருபத்துநான்கில்), ordinals (2வது → இரண்டாவது), ranges, units. Each becomes a test of our Tamil grammar |
| NeMo audio-based TN (`--n_tagged`) | en (+ some langs) | n-best candidates | Prior art for "pick the reading closest to the ASR" (§5.6) |
| Qwen-Audio-3.0-TTS eval (arXiv 2607.23938) | zh, en, 1,375, not released | Multi-ref lists | Methodology to copy: per-span binary, list of acceptable readings |
| gradium/tts-hard-sentences-202610 | en/fr/es/pt/de, 500 × 5, CC-BY-4.0 | text only | Category ideas: ranges, alphanumeric codes, order numbers, mixed fields |
| PolyNorm-Bench (Apple, EMNLP-Ind 2025) | 8 langs, no Indic, 27 categories × 20 | single ref | The 27-category list as a coverage checklist |
| EmergentTTS-Eval (NeurIPS 2025 D&B) | en | judge-scored | English hard cases (phones, URLs, units) |
| IndicVoices-R | 22 Indic, 1,704 h, CC-BY-4.0, gated | verbatim + normalised transcripts *(unverified whether numbers are spelled out)* | If the verbatim field spells numbers, it is the only source of *real* spoken amount and date phrasing in hi/ta. Worth checking access |
| Manghat et al., Interspeech 2022 (ml-en code-switched TN for TTS) | ml-en, no release found | — | Closest methodological analogue for Indic code-mixed TN |
| Deviyani & Black (CMU, S4SG) "TN for all languages" | — | protocol | How to elicit alternative number readings from native speakers (useful for §4.6) |
| sarvam1-hinglish-tn-lora (community, HF) | Hinglish, ~8k synthetic pairs (not released) | — | Shows what a competitor's output looks like ("PNR-8392" → "pee-en-aar eight three nine two") |
| Hinglish-TOP / CST5; MASSIVE hi-IN / ta-IN; Gupta et al. 2020 banking dialogues *(release unverified)*; CodeMix_Query_Normalization_India | carriers | slot tags at best | Carrier phrasing and prompt seeds for the LLM writer, not gold |
| razorpay/ifsc | all RBI IFSCs + bank names, code MIT *(data licence unverified)* | — | Real IFSC codes and bank names for the ID sampler |

### 2.3 Number-word libraries (tested locally)

| Library | hi | ta | lakh/crore | decimals | ordinals | dhai / saade / sava / paune / irandarai |
|---|---|---|---|---|---|---|
| `num2words` 0.5.x | ✗ (NotImplemented) | ✗ | `en_IN` only | `en_IN` | `en_IN` | ✗ |
| `indic-numtowords` 1.1.0 (AI4Bharat) | ✓ integers | ✓ integers, sandhi not joined | ✓ | ✗ (`1.5` → KeyError) | ✗ | ✗ |
| AI4Bharat `indic-punct` (ITN, MIT, dormant since 2023) | ✓ | ✓ | ✓ | partial | — | — |
| NeMo hi / hi_en grammars | ✓ | ✗ | ✓ | ✓ | ✓ | **✓ (Hindi only)** |
| Kenpath | ✓ | ✓, visibly broken on sandhi | ✓ | ✓ | ✓ | ✗ |
| ours: `normaliser/wfst/`, `p3lib` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ hi, partial ta |

**No library produces Tamil fractional amounts** (இரண்டரை கோடி, முக்கால்). Those, and the Tamil sandhi and case
forms, must be hand-authored in our grammar and checked by a Tamil speaker. That is the biggest single manual cost
in §6.

### 2.4 Verified dead ends

There is no IndicTN or IndicITN dataset, and no TN data release from Sarvam, Krutrim, BharatGen or Bhashini. There is
no Hugging Face Hinglish written→spoken number set. NeMo *TN* has `hi`, but no `ta` and no `hi_en`.
shubham-Bgs Text-Normalization-Hindi is garbled. Kenpath `hi`/`ta`/`en` data has input and category only, with no
spoken gold. Google TN English is unreachable (403).

---

## 3. What the repo already has, and where it stops

### 3.1 Assets

| Asset | Path | What it gives | Gap |
|---|---|---|---|
| **Gemma-tagged `gemma_v1` (current)** | The cluster `workdir/member_b/rime-train/out/train/gemma_v1.jsonl.gz`; code `dataset_generation/data/gemma_labels/` (branch `member_b/tagger-train`) | 411,498 real code-mixed rows tagged per token with the 14 `TAGGER_CLASSES` + `lang` (prompt v3e). Held-out splits `test_in` 7,039, `test_b` 5,915 (SETU + CivicDex, never trained on), `test_c` 4,832 (COMI-LINGUA). Fact spans over all splits include 56k DATETIME, 37k MONEY, 36k ID, 7.5k PHONE, 4k EMAIL | **Tag gold, not spoken-form gold:** no readings, no values. The labels are Gemma's, so this is a silver key. A hand check of 120 tagger-vs-Gemma disagreements found Gemma right in 45 %. Mostly chat and social text, not agent replies. Three uses: (a) score the tagger slice on its test splits, (b) take real carriers and real fact surfaces from it to seed §4, (c) tag our own test rows with the **same v3e rules**, so tagger results stay comparable |
| 500 "handwritten" replies (310 hi-en, 190 ta-en): **obsolete** | `frontend_pipeline/data/handwritten_eval/` | Old p3 markup with facts `{raw\|type.lang}`, names `<Latin\|native>`, `hi` spellings of plain words. Fact counts: 210 id, 304 amt, 183 time, 196 date, 214 num, 32 pct, 16 upi | **Written by LLM agents** following `EVAL_SPEC.md` despite the folder name (WFST report §0). Few Tamil rows. Writers chose the reading language (`.hi`/`.en`), which is noisy, and `ta-en` is forced to `.en`. No `ta` native spellings for Tamil plain words. No acceptor. The current value-level metric is **saturated** on it (99.3 % fact accuracy) |
| Scorer val (1,022 items) + 4 packed human items | `frontend_pipeline/data/scorer_val/` | NeMo hi/en, Svara hi, Proteno ta/en, 22 handwritten confusables, `accepted_readings` / `forbidden_readings` per span | Public parts are monolingual and single-reference. Only 4 packed code-mixed items |
| `accepted(f)` reading enumerator | `normaliser/p3lib/layers/layer4_render_v2.py` | Value → list of readings. `₹2.5 cr` → 54, `15/08/2025` → 109, `4:30` → 7 | Under-generates IDs (see below). Tamil coverage is thin |
| `fact_said(f, text)` value parser | `normaliser/p3lib/score.py` | Text or ASR → values (hi/en/ta number words in any script) → compares to the fact. This is already an ITN-style value check | Boolean per fact; no precision side (invented facts) and no error class |
| pynini grammars | `normaliser/wfst/` | Cardinal en/hi/ta, MEASURE n-best | Not yet used as a *reference acceptor* |
| v3 generation machinery | `dataset_generation/data/synthetic/v3/`, `specs/TAXONOMY.md` | Briefs per coverage cell, validator, near-duplicate check, reading-language rule (94.8–100 % inter-annotator agreement), lessons learned | Built for *training* templates. The test set needs a held-out variant |

### 3.2 Why lists break: the ID explosion

`accepted()` for `+91 98765 43210` returns 7 readings. It has no "double", it never mixes languages inside the
number, and it only uses the written grouping. Appendix B accepts much more: "digits one at a time **or in natural
groups of two**, in **either language**", "double/triple" for repeats, and `0` as zero / oh / shunya / பூஜ்ஜியம். A
count with one language pair (2 languages per token, 1- or 2-digit groups, "double x" for repeated pairs, extra zero
variants) gives:

| ID | Readings, language free per token (first count) | Readings under the frozen policy (§4.5: one language per digit run) |
|---|---:|---:|
| `4521` (masked card tail) | 44 | 10 |
| `9876543210` (phone) | 24,960 | 288 |
| `9999012345` (phone with repeats) | 34,560 | 432 |
| `123456789012` (Aadhaar) | 149,760 | 576 |

(Count script in appendix A. It ignores triple, so it is an order of magnitude, not a final number.)

**Update after the policy freeze (2026-11-03).** The rule that consecutive digits stay in one language (§4.5, decision
2) cuts the ID counts by about two orders of magnitude. A few hundred readings can be listed, so the IDs on their own no
longer force a grammar. Dates and amounts still multiply (day form × month language × year form × currency position),
and so do IDs with several digit runs. The acceptor stays the scoring truth, and lists stay its bounded export.

Dates multiply too: day ordinal or cardinal × month in either language × "of"/"the" × year as "twenty twenty-five",
"two thousand twenty-five" or Hindi "do hazaar pachchees". This is why 109 readings for one date is already
incomplete.

**Consequence.** Listing is fine for amounts, times and short dates. For IDs and full dates, the true gold is a
**grammar**. A listed-only scorer would wrongly mark valid readings as wrong, which the official scorer would not
do ("unlisted but follows Appendix B" counts as correct).

### 3.3 Lessons from the WFST + BERT report (`docs/archive/reports/wfst_bert_rerank_report.pdf`)

That report ran the current pipeline on the 500 replies. Seven of its findings change how this set is built:

| Finding there | Consequence for the test set |
|---|---|
| The frontend scores **99.31 % fact accuracy** with `fact_said`; the lookup baseline scores 84.85 % | The current set and metric are near the ceiling and cannot separate good systems. The new set needs the hard slices (§4.4) and the strict acceptor score (§5.2). The value check is lenient: it accepts "four colon thirty" |
| Synthetic held-out-template accuracy is ~87 %, against ~70 % on the agent-written eval: **models learn template phrasing** | A test set from the same generator as the training data overstates performance by ~16 points. Hold out whole **template families and writer specs**, check n-gram overlap against training, and add a **human-written slice** (§4.7). It is our only check against generator style, and the closest thing to the other teams' replies we will be scored on |
| Reading-language labels are agent-made and inconsistent (TIME: 63 % Hindi in the templates, 72 % English in the eval). Appendix B accepts **either** language, so the fact score cannot see the choice | Do **not** gold-label a single reading language for a fact. The acceptor accepts both. Prompt v3e now assigns the reading-language *tag* by a fixed rule, so use that for the tagger. A "preferred language" label for the naturalness question must still come from people (or listeners), stored as a soft diagnostic, never as a fact error |
| Grammar coverage is **17 %** of eval facts (plain integers only); DATETIME (379) and MONEY (304) have no grammar | The acceptors in §4 are the *same work* as the frontend's missing grammars, so building them helps twice. But see the next row |
| The cardinal WFSTs were tested only against `p3lib`: "a bug in p3lib would be copied" | **Gold and system must not share code blindly.** If the frontend's grammar and the gold acceptor are one FST, a shared bug scores as correct. Build the acceptor as a separate, over-generating *covering* grammar (policy, not a preferred form), test it differentially against `accepted()` and the system grammar, and have a speaker check sampled paths (§4.6) |
| The pipeline eval is **blind to transliteration**; `name_translit` was not wired up, and unseen-name xlit is 76 % (hi) / 65 % (ta) | The set must carry native-script gold for **every** plain word (the `hi` lists exist; add `ta` lists for romanised Tamil and per-word `lang` for Tamil script), so word-level transliteration and language can be scored (`MixProxy`, §5.5). Names need their own slice and the reference clips |
| A span-filter bug **silently dropped 40 %** of facts | The gold builder and scorer **assert** that every reply and every fact is scored. A failed consistency check raises an error and never skips. Report per pair by default (ta-en "free" items inflated the overall numbers there) |
| LETTERS are domain acronyms (OTP, EMI, UPI, PAN); caps text mixes them with shouted words (`AAPKA`, `HAI`); `IPO` doubles as Tanglish "ipo" (now) | Add an **acronym vs shouted-word** slice in the CAPS register. It is a pipeline test, not a fact |

---

## 4. Building the set

### 4.1 Principle: value first, text second

An LLM is good at fluent code-mixed carrier text and bad at producing digits and readings consistently. So we split
the work:

```
coverage grid ──► fact sampler ──► typed facts {type, value, surface_format, reading_lang_hint}
                                      │
open LLM writer ◄── brief(cell, placeholders, domain, register, genre)
      │  writes the reply with {F1} {F2} <N1> placeholders, plus per-word language for plain words
      ▼
renderer: placeholder → surface form in the sampled format (₹2.5 cr, 2.5 crore, Rs. 2,50,00,000/-)
      ▼
validator (parse back every fact, ≤40 words, script policy, no digits outside facts, n-gram dedupe vs train)
      ▼
gold builder: value → Appendix-B acceptor (pynini) + bounded list export + forbidden readings
      ▼
human pass: stratified sample check of text + readings; name recordings with consent
```

The *value* is fixed before any text exists. Gold readings are derived from the value by code, so they cannot
disagree with the surface. The LLM never writes a number. This matches the v3 lesson (`DATA_GENERATION_LESSONS.md`, still valid although spec v3 itself is obsolete) that labels the writer chooses
are inconsistent and labels computed in code are not.

PS constraint: Part 3 *training* data must come from open models with frozen settings. The test set is not training
data, but for reproducibility and to keep one toolchain we use an open model (the v3 plan already names an open teacher
behind headless agent sessions) and record model, revision, brief and seed in the manifest. Seeds go through
`shared.rng.rng_for`.

### 4.2 Coverage grid

Each axis is stratified, and pairwise combinations are covered, CheckList / covering-array style. We do not sample
uniformly.

| Axis | Levels |
|---|---|
| Pair / script | hi-en Latin; ta-en Tamil script + Latin English; ta-en with romanised Tamil words (seen in agent text, not the PS default; small slice) |
| Domain | banking, cards, UPI/payments, loans/EMI, insurance, healthcare/appointments, pharmacy, rail/air/bus travel, telecom, e-commerce/delivery, government (Aadhaar, PAN, passport, ration, tax), utilities. Held-out domains from `specs/TAXONOMY.md` only in test |
| Genre / register | chat, SMS shorthand (`pls`, `h`, `nhi`), WhatsApp, IVR script, notification, LLM-assistant voice; ALL CAPS, lowercase, no punctuation |
| Fact class × format | table 4.3 |
| Facts per reply | 1 / 2–3 / 4+ |
| Position | fact at the start, middle, end, after a homograph (`to`, `the`, `main`), glued to a suffix (`₹500-ku`, `4 baje`) |
| Matrix language of the carrier | Hindi- or Tamil-dominant, English-dominant, balanced. Used only to stratify. It is **not** a gold reading-language label (§3.3) |
| Names | Hindi, Tamil, other Indian; non-obvious romanisations (Laxmi, Sreya, Karthick); with titles (Dr., Mrs.) |

### 4.3 Fact classes and formats

Classes are the current 14 `TAGGER_CLASSES` + `lang` (`shared/semiotic.py`; the rules are in labelling prompt v3e,
`dataset_generation/data/gemma_labels/prompt.py` on `member_b/tagger-train`). The old p3 markup and its 31 labels are
obsolete and not used here. Each test row stores token tags and `lang` by the v3e rules, so the tagger can be scored on
it. On top sits a fact layer: value, acceptor and bounded readings. The v3e *reading-language* rule only decides the tag;
it never decides whether a fact is correct, because Appendix B accepts both languages.

| Class | Surface formats to cover | Reading issues the gold must encode |
|---|---|---|
| **MONEY** (official: amount) | `₹4,500` `Rs. 4500/-` `INR 4500` `4500 rupees` `₹4.5k` `₹2.5 cr` `2.5 crore` `₹3.5 lakh` `1.75 L` `12 lac` `₹1,20,000` (Indian grouping) `120,000` (Western grouping) `₹499.00` `₹99.50` (paise) `$200` `₹2-3 lakh` ranges | lakh/crore in hi/en/ta (latcham, kodi); dhai, saade, sava, paune, dedh / Tamil irandarai, mukkal; "two point five"; currency word before or after; paise ("ninety nine rupees fifty paise" vs "ninety nine point five zero"). **Forbidden:** million/billion when the text uses lakh/crore; "rupee sign" |
| **DATETIME**: date (official: date) | `15/08/2025` `15-08-25` `15.08.2025` `05/11` `15 Aug` `Aug 15` `15th August` `1st Jan 2026` `August 15, 2026` `2025-08-15` | Day ordinal or cardinal; month in either language (agast / ஆகஸ்ட்); year as a pair, as thousands, or in Hindi; DD/MM order is assumed (Indian), and `05/11` can be 5 Nov only. **Forbidden:** reading slashes |
| **DATETIME**: time (official: time) | `4:30` `4.30` `4:30 PM` `4 pm` `10am` `16:30` `16:30 hrs` `9 baje` `सुबह 9 बजे`-style cues | saade chaar, sava, paune; Tamil naalarai mani; "four thirty", "half past four"; 24-hour "sixteen thirty"; am/pm said or turned into subah/shaam/raat (needs a policy decision, §4.5). **Forbidden:** "colon" |
| **PHONE** (official: ID) | `9876543210` `+91 98765 43210` `98765-43210` `022-2345 6789` | Every digit in order; 1- or 2-digit groups; double/triple; zero/oh/shunya; "plus nine one" |
| **ID** (official: ID; sampler follows real formats: IFSC `AAAA0XXXXXX` from razorpay/ifsc; PAN `AAAAA9999A` with the 4th letter as holder type; Aadhaar 12 digits, first 2–9, Verhoeff check; mobile 10 digits starting 6–9; PNR 10 digits; vehicle `SS 00 AA 0000` and BH series `YY BH 0000 AA`; UPI `handle@psp`) | PNR `8204417765`, vehicle `MH 12 AB 1234`, PAN `ABCPS1234F`, IFSC `SBIN0001234`, flight `6E-2134`, ticket `#TKT8841`, masked `XXXX4521`, Aadhaar `1234 5678 9012`, policy/order numbers | Letter names in English; "X X X X" or "ending with"? (§4.5); hyphen and `#` not read, or read as "hash"? |
| **EMAIL** (UPI ID or email; official: ID) | `rahul.sharma@oksbi` `priya99@ybl` `meena.k@gmail.com` | Word-like parts as words or spelled out; `@` as at / at the rate; `.` as dot; digits as above |
| **CARDINAL, ORDINAL, FRACTION, MEASURE, RANGE** (not official facts, except a RANGE of money, dates or times) | `2`, `1.5`, `3rd`, `3வது`, `½`, `7.25%`, `5 kg`, `2 GB`, `₹2-3 lakh`, `4-7 PM` | Kept as a separate *pipeline* slice; not counted in the facts score |
| **NAME** (+ **ABBREVIATION** titles) | Latin in hi-en, Tamil script or Latin in ta-en, with titles | Gold is the native-script spelling plus the reference clip; text-side scoring is sound-key match only |

### 4.4 Slices beyond the random grid

| Slice | Size (per pair) | Why |
|---|---:|---|
| **Confusables** (EngConf-style) | 100 | `1/4` date vs fraction, `1995` year vs PNR digits, `911`, `2.5 cr` vs `CR` (credit), `Dr` doctor vs drive, `the`/थे, `main`/मैं, Apple brand vs fruit |
| **Hard formats** (Thutmose HARD-style) | ≥ 30 per class | Rare but valid formats: paise, Western grouping on a lakh-scale amount, 24-hour times, 2-digit years, IDs with repeats |
| **Suffix glue** (ta-en) | 80 | `₹500-க்கு`, `4 மணிக்கு`, `PNR-ஐ`, `meeting-ல` |
| **Streaming** | 50 | Facts split across a chunk boundary, so we can test the "few words of lookahead" novelty claim |
| **Names-heavy** | 50 | 3+ names per reply, mixed-origin names, titles |
| **Acronyms vs shouted words** | 60 | CAPS replies with OTP/EMI/PAN next to `AAPKA`/`HAI`; `IPO` vs Tanglish `ipo`; `IN`, `AM` |
| **Invariance pairs** (CheckList INV) | 100 pairs | The same fact value in two carriers or two surface formats (`₹500` / `Rs. 500` / `500 rupees`; a PNR in a hi-dominant vs an en-dominant sentence). The value must survive both; the reading language may differ. Catches context-driven digit errors |

### 4.5 Policy decisions (frozen 2026-11-03)

Appendix B leaves these open. They were decided on 2026-11-03 and are now the policy for the gold, the acceptors and
the generation prompts:

1. **Digit grouping ignores the written spacing.** Any segmentation of a digit run into 1- and 2-digit groups is
   accepted, whatever spaces or hyphens the text shows (`98765 43210` can be read 9-8-76-54-32-10). Spacing in the
   *spoken* answer does not matter either.
2. **Consecutive digits stay in one language.** A run of digits is read wholly in Hindi, wholly in Tamil or wholly in
   English. "nau eight saat" is **not** accepted. Runs separated by letters or symbols (`MH 12 AB 1234`) are separate
   runs, and each picks its language on its own. Letters are always English letter names.
3. **Time-of-day words.** Accept am/pm spelled out ("a m", "p m", "ay em", "pee em") and, in place of am/pm or next to
   it, the period words:
   - Hindi: subah, dopahar, shaam, raat, and formal pratah (प्रातः) and saayan / saayam (सायं).
   - Tamil: kaalai (காலை), madhiyam (மதியம்), maalai (மாலை), iravu (இரவு), plus vidiyarkaalai (விடியற்காலை) and
     saayangaalam (சாயங்காலம்).

   The period word must match the clock: 4:30 PM can be shaam or dopahar, never subah. Dropping am/pm entirely is
   also accepted.
4. **Masked digits** `XXXX4521`: only the spelled form ("X X X X four five two one") is accepted. "Ending in four
   five two one" is not, because Appendix B requires every character to be read.
5. **Four-digit runs read as pairs** ("nineteen ninety-five" for `1995` after PNR): accepted for **any** four-digit
   run, because Appendix B allows groups of two. It reads oddly in an ID, but it is a valid spoken form.
6. **Scale words for large amounts follow the written grouping.**
   - **With commas**, the comma pattern decides the system. Indian grouping (`1,20,000`) is read in lakh/crore
     (latcham/kodi). Western grouping (`120,000`) is accepted in **both** systems: "one lakh twenty thousand" and "one
     hundred twenty thousand". The ban on changing scale applies only when the text *writes* lakh or crore (`₹2.5 cr`
     can never be "twenty-five million").
   - **Without commas** (`120000`), the number defaults to the system of the language it is read in. Hindi and Tamil
     readings use lakh/crore (latcham/kodi). English readings use the Indian system too ("one lakh twenty thousand"),
     because the replies are Indian voice-agent text.
7. **Tamil register**: spoken (naalu, rendu) and formal (naanku, irandu) number words are both accepted.
8. **"Hundred" for a four-digit run ending in 00** (added 2026-11-03): accepted. `1800` in a toll-free number can be
   "eighteen hundred", and `1900 hrs` can be "nineteen hundred hours", in either language (अठारह सौ, பதினெட்டு நூறு).
9. **`#` inside an ID** (`#TKT8841`, `press 9 then #`; added 2026-11-03): reading it ("hash") and leaving it silent are
   both accepted. In USSD codes (`*123#`) the symbols are part of what is dialled, so they stay required.
10. **Off-policy script in the real slice** (Devanagari hi-en, romanised ta-en; added 2026-11-03): these rows stay in
   test, and the results are also reported per script.

### 4.6 Human verification and names

- **Readings:** two bilingual checkers per pair review a stratified 20 % sample of facts. They see the value, the
  bounded list and 5 random acceptor samples, and mark "a speaker would say this" / "would not" / "missing reading".
  A "would not" on an acceptor sample is a grammar bug. Measure agreement (κ) as in `v3/agree.py`, fix the grammar,
  and re-sample.
- **Text:** the same checkers mark unnatural replies, replies longer than 40 words, and wrong per-word language
  labels.
- **Names:** each distinct name is recorded once per speaker with signed Appendix D consent. To keep the recording
  load small, the generator draws names from a **fixed pool** (for example 150 hi + 150 ta names, a held-out part of
  `layer2_names_table`), so one recording serves many replies.

### 4.7 Size

| Tier | hi-en | ta-en | Use |
|---|---:|---:|---|
| Mid-term submission | 50 | 50 | Hand-picked from the generated pool, fully human-checked, all names recorded |
| Internal dev | 500 | 500 | Tuning; gold acceptors; human-checked sample |
| Internal test (frozen) | 500 | 500 | Never tuned on; headline numbers |
| Slices (§4.4) | ~400 | ~490 | Reported separately |
| **Human-written** | 100 | 100 | Written by bilingual team members who have not seen the generator output or the templates. Same schema and gold builder. The only check against generator-style overfitting (§3.3); report it as its own column |
| `gemma_v1` `test_b` / `test_c` (tag key only) | ~5.9k + 4.8k rows, mostly hi-en | — | Tagger slice only: span F1 and `lang` against Gemma's silver labels. No readings |
| ~~`handwritten_eval` (500)~~ | — | — | **Obsolete** (old markup, written by LLM agents). Do not re-gold it. Old results that cite it stay as they are |

Roughly 1,000 facts per pair in test gives a 95 % CI of about ±2–3 points on fact accuracy, with the bootstrap over
replies as Appendix A requires. That is enough to separate systems whose accuracy differs by 5 points.

---

## 5. Scoring

### 5.1 Three questions, three numbers

| Question | Metric | Ranks systems? |
|---|---|---|
| Would a listener mark this fact correct? | **Fact accuracy (acceptor match)** | **Yes, headline** |
| Is the meaning intact, and did the system invent or drop facts? | **Value F1** (precision and recall over parsed values) | Yes, second key |
| How far off is a wrong fact? | **Min normalised edit distance** to the acceptor | No, diagnosis and training reward |

Plus the **error taxonomy** per fact, and per-word language accuracy for the 2-point block.

### 5.2 Fact accuracy (mirrors the official rule)

For a fact `f` with acceptor `A_f`:

1. **Locate the span.** Systems output text, not spans, so we align the output to the input. Non-fact words
   (anchors, normalised to a sound key) are matched in order, and the fact's window is the text between the anchors
   on either side. Inside the window we search for the longest substring in `A_f`. The current L2 rule ("any accepted
   reading is a contiguous substring of the whole output") is looser. It can credit a reading that belongs to a
   *different* fact in the same reply (two amounts with the same value, or a date and a time that share digits).
2. **Normalise** both sides the way a listener's answer is normalised: NFC, lowercase, strip punctuation, collapse
   spaces. Then map each word to a key in two tiers:
   - **Inside fact windows**, map to a **lexicon token**: `saat` / `सात` / `seven`-as-Hindi-numeral → `NUM7`,
     `crore` / `करोड़` / `கோடி` / `kodi` → `SCALE_CR`, `double` / `डबल` → `DOUBLE`. Build the acceptor over these tokens.
     A soundex-style key is too coarse here, because a light vowel or aspirate fold can turn one value into another.
   - **On context words**, use the sound key (`score.sound_key` already romanises Devanagari/Tamil and merges
     spelling variants), with a small CER tolerance in the style of PolyWER or MUCS 2021 T-WER.

   Never use Whisper's `BasicTextNormalizer` on Indic text. It strips matras and viramas, which inflates scores
   (Manohar et al., EMNLP 2024).
3. **Match**: `match(f) = 1` iff some window substring is accepted by `A_f`. For PERSON, use the sound-key match
   against the native spelling on text, and the reference-clip comparison on audio (the L4 plan in
   `docs/research/literature/scoring.md`).
4. **Aggregate** as in the PS: score per reply = share of its facts matched; measure = mean over replies; bootstrap
   over replies.

Because the acceptor is the full policy, "valid but unlisted" is automatically correct, as it is officially. We also
log *whether the matched reading was in the exported list*, which tells us if the list is good enough to submit.

### 5.3 Value F1 (meaning, plus a precision side)

Parse the output (or the ASR transcript) into typed values with an ITN parser. `fact_said` already does most of this.
Match the values to gold facts by type and position.

- **Recall** = gold facts whose value is recovered (in any form, even one that breaks the policy).
- **Precision** = recovered values that correspond to some gold fact. A system that adds an amount, repeats a digit
  group or turns `2.5` into `2.5 crore` *and* `25 lakh` loses precision. The acceptor match alone never sees
  insertions outside the window.

Why both: fact accuracy can be 0 while value recall is 1 (for example "four colon thirty"). That gap is *format
error*, which is cheap to fix with rules. Value recall 0 is *unrecoverable*, which is a real model failure. Zhang et
al. (2019) and Thutmose make the same split.

### 5.4 Error taxonomy (per fact, mutually exclusive, first match wins)

| Code | Definition | Example (`₹2.5 cr`) |
|---|---|---|
| `OK_LISTED` | In acceptor and in exported list | "dhai crore rupaye" |
| `OK_UNLISTED` | In acceptor, not in list | "rupees two point five crore" if not listed |
| `FORMAT` | Value right, policy violated | "rupee sign two point five crore", "four colon thirty" |
| `SCALE` | Scale changed | "twenty five million" |
| `DIGIT` | Value differs (digit dropped, inserted or swapped; wrong hour) | "two point five lakh" |
| `RAW` | Fact copied untouched (digits or symbols left in the TTS input) | "₹2.5 cr" |
| `MISSING` | Nothing in the window | — |
| `WRONG_LANG_SCRIPT` | (text side only) right value, but written in a script the TTS cannot read | — |

Report counts per class × code × pair. The table shows where to work far better than any single scalar.

### 5.5 Edit distance: what it is good for

The proposal was a mix of facts F1 and edit distance from an accepted reading. Edit distance is well defined against
an acceptor: `shortestdistance(hyp ∘ E ∘ A_f)`, where `E` is an edit transducer. That gives the lattice-oracle
distance without enumerating the 25,000 phone readings. It is the HyTER construction from MT (Dreyer & Marcu, NAACL
2012: meaning-equivalent networks with billions of references, scored by distance to the closest path). Kyle Gorman's
`EditTransducer` implements it on pynini; it is not on PyPI, so we would vendor it. Run it at word or lexicon-token
level to keep the edit FST small.

| Use | Verdict |
|---|---|
| Ranking systems for Part 3 | **No.** The official score is binary per fact. "nine eight seven six five four three two one" (one digit dropped) has a word edit distance of 1 out of 10 and scores 0 with listeners. "do dashamlav paanch crore" against the nearest listed "dhai crore" has a large distance and scores 1. Edit distance is anti-correlated with the official score on exactly the cases that matter |
| Diagnosing near-misses | **Yes.** Within `FORMAT` and `DIGIT`, the edit distance and the aligned edit show *which* token broke |
| Training reward / RL / MBR for the learned frontend | **Yes**, as a dense signal under a hard constraint: `reward = 1[value preserved] × (1 − ned)`. The value gate stops "close but wrong number" from being rewarded |
| Mixed-language words (non-fact) | **Yes.** Character edit distance on sound keys of the non-fact words (transliteration quality) |

A blend in the style of `0.7 · span_ok + 0.3 · (1 − d_context)`, gated to 0 by any kill flag, is a reasonable
*dashboard* number. Its weights are arbitrary until they are calibrated against human scores. We prefer weights that
come from the PS itself.

**A safety net against grammar gaps.** Count a fact as correct if the acceptor accepts it, **or** if its ITN value
equals the gold value and a policy checker passes (every ID character present; no "colon", "rupee sign" or scale
change). Every fact credited only by this second route is logged as `OK_UNLISTED` and audited by hand: it is either a
missing grammar path, which we add, or a checker bug.

If one number is needed for the dashboard, use the PS-shaped proxy
`P3_text = 3 × FactAcc + 2 × MixProxy`, where `MixProxy` is per-word language/script accuracy on non-fact words (and
on audio, the L5 proxies). Show Value-F1 and the taxonomy next to it. Do not average in edit distance.

### 5.6 Prior art for this kind of scoring

| Work | What it does | Take-away for us |
|---|---|---|
| Covering grammars (Zhang, Sproat et al., CL 2019) | Over-generating WFSTs that list every licit verbalisation of a span; used to constrain neural TN | Same object as our acceptor. We use it as a *reference*, they used it as a *constraint*. One grammar can do both jobs: score, and guard the learned frontend |
| HyTER (Dreyer & Marcu 2012) | Huge reference networks, score = distance to the closest path | §5.5 |
| MR-WER (Ali et al., ASRU 2015) | Union of several references, per word | Fine for spelling variants, wrong for spans ("nine nine" vs "double nine" differ in length) |
| PolyWER (Kadaoui et al., EMNLP-F 2024); MUCS 2021 T-WER | Code-switched WER: a word may match its transliteration (CER threshold) or, in PolyWER, its translation | Use the transliteration tolerance on context words. Translation matches are too lenient for facts |
| NeMo audio-based TN | Non-deterministic WFST, n candidates, keep the lowest CER against ASR | "Distance to the nearest reading" over an explicit n-best list |
| Qwen-Audio-3.0-TTS report (2026) | LLM judge; binary per target expression; human-written lists of acceptable verbalisations | Binary per span, like ours, but no agreement study. We use deterministic matching plus a human calibration |
| EmergentTTS-Eval (2025) | ~240 "complex pronunciation" items (phones, URLs, units), model-as-judge | Useful as a source of English hard cases; not multi-reference |
| PolyNorm (Apple, EMNLP 2025 industry) | One spoken convention per language, WER | The single-reference approach Appendix B rules out |
| Zhang & Bartley, ICASSP 2024 | Exact match, then a manual taxonomy (format, unrecoverable, ...) | Our §5.4 taxonomy automates their manual one |

No published code-switched hi-en or ta-en TTS/TN benchmark with number-aware, multi-reference scoring turned up in
the survey. That gap is also a point we can make in the report.

### 5.7 Text side vs audio side

The same acceptors serve both:

- **Text (L2):** frontend output → fact accuracy, value F1, taxonomy. Fast; runs on every commit.
- **Audio (L3):** TTS → two ASR judges (Whisper-large-v3, IndicTranscribe) → the same matcher on the transcript. ASR
  writes digits sometimes, so the value parser is the fallback. A digit transcript of a correct reading is
  "probably said correctly", not a match. Track the judges separately, as `docs/archive/plans/scorer.md` already requires.
- **Calibration:** on the 50 + 50 mid-term replies, a few of us transcribe the audio by the official instructions.
  Report agreement of L3 with that. If κ < 0.7, fix the matcher or the acceptor before trusting L3.

---

## 6. Plan (where the work lives)

| Step | Output | Owner path |
|---|---|---|
| 1. ~~Freeze the policy decisions in §4.5~~ (done 2026-11-03) | §4.5 | this report |
| 2. Appendix B acceptors per class (hi/en/ta lexicons; colloquial Hindi harvested from the NeMo `hi_en` ITN tests; Tamil fractions, sandhi and case forms hand-authored and checked against Kenpath issue #4; digits, dates, times, amounts, IDs) over sound keys; `readings(f, n)` bounded export | pynini grammars + tests (round-trip: every listed reading is in the acceptor; `accepted()` ⊂ acceptor) | `normaliser/wfst/` |
| 3. Fact sampler + coverage grid + held-out name pool | typed facts JSONL | `dataset_generation/data/synthetic/` (test variant of v3 briefs) |
| 4. LLM writer with placeholders, validator, dedupe against all training data | replies JSONL | same |
| 5. Gold builder | `inputs/*.txt`, `answers/*.json` (spans, values, acceptor id, bounded readings, forbidden readings, name clip ids) | `frontend_pipeline/data/` (new frozen set) |
| 6. Human pass + name recordings | verified flags, wavs, consent forms | same |
| 7. Matcher: anchor alignment + acceptor match + value F1 + taxonomy + NED | scorer v5 | `frontend_pipeline/eval/scorer/` (reusing `normaliser/p3lib/score.py`) |
| 8. Baselines on the set: identity, `LookupBaseline`, sarvam-m (App. C), our pipeline | first table | `experiments/` run, logged in `LOGBOOK.md` |

Step 2 overlaps with the "Recommended order" of the WFST report (DATETIME, MONEY, MEASURE, ORDINAL, FRACTION
grammars). Do them together, but keep the **gold acceptor** (an over-generating policy grammar under `answers/`) and
the **system grammar** (which picks a preferred reading) as separate objects, with a differential test between them
(§3.3).

Pilot first (v3 lesson 4): 40 replies per pair through steps 3–7, read by hand, then scale up.

**Update 2026-11-03.** The build is now planned with Gemma 4 31B writing and annotating every row (real, legacy, grid,
trap and abbreviation slices; midterm/dev/test splits; 28 traps; independent of our system): `eval_set/PLAN.md` (code in `eval_set/`). It replaces steps 3–6 above.

---

## 7. Risks

| Risk | Mitigation |
|---|---|
| The grammar over-accepts (a reading no speaker would say counts as correct) | Human "would not say" check on acceptor samples (§4.6); `forbidden_readings` as explicit negative tests |
| The grammar under-accepts (we score ourselves down on valid readings) | Log `OK_UNLISTED` and audit misses with a small edit distance by hand. These are usually missing variants |
| Our generator's style ≠ other teams' replies | Keep the human-written slice as a separate column; seed carriers from real `gemma_v1` text; vary genres; after the mid-term, add the other teams' pooled replies if they are released |
| Leakage into training data | Test generation never sees training templates; n-gram Jaccard check against all training files (v3 `check_data.py`) |
| Gold and system share a grammar bug, which then scores as correct | Separate covering grammar for gold; differential tests; human path sampling (§3.3) |
| Rows or facts silently dropped by the builder or scorer | Hard asserts on counts; per-pair reporting by default |
| Name recordings take time | Fixed name pool; record early; text-side sound-key proxy until clips exist |

---

## Appendix A: ID reading count

First count, with the language free per token. Under the frozen policy (one language per run), the count is
`2 × count(s, L=1)`.

```python
from functools import lru_cache
def count(s, L=2, zero_extra=1):          # L languages per token; zero has an extra variant (oh / shunya)
    @lru_cache(None)
    def f(i):
        if i == len(s): return 1
        tot = (L + (zero_extra if s[i] == "0" else 0)) * f(i + 1)          # single digit
        if i + 1 < len(s) and s[i] != "0": tot += L * f(i + 2)              # two-digit group
        if i + 1 < len(s) and s[i] == s[i + 1]: tot += L * f(i + 2)         # "double x"
        return tot
    return f(0)
```
