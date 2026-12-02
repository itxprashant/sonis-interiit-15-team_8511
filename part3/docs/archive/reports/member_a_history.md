# Member A's work, day by day (2026-10-24 to 2026-11-04)

A chronological record of everything committed under the author name **Member A** (`member_a@example.org`) on any branch,
plus the work that sits uncommitted in the working tree on 2026-11-04. It is built from `git log --all`, the diffs of each commit,
and the project's own records (logbook, plans, reports, READMEs), which are quoted where they say it best.
Code is the source of truth; if a number here disagrees with a file, the file wins.

All times are IST (+05:30), as git records them.

## How to read this, and what is left out

- **Included:** the 23 commits authored by Member A (full list in section 1), and the uncommitted work of 2026-11-04 (section 11).
- **Left out on purpose:** 13 commits by `member_b` (Member B's account) and 7 by `Ubuntu <ubuntu@team-server...>`.
  All 7 `Ubuntu` commits sit only on `member_b/*` branches (`member_b/synth-v4`, `member_b/scorer-tamil`), so they are treated as Member B's.
  **If any of them are yours, tell me and I will add them.** Teammate work that the history refers to is mentioned only as context,
  and is always labelled as theirs.
- **Where a claim comes from.** Each section ends with the source files. Quotes are verbatim and marked as quotes.
- **Co-author trailers** on the commits: `Co-authored-by: Cursor` (24 Oct to 31 Oct), `Co-Authored-By: Claude Sonnet 5.5` (1 Nov to 3 Nov),
  `Co-Authored-By: Claude Opus 5.5` (4 Nov). Four commits carry no trailer (`7452ac3`, `251d54a`, `261c49b`, `653d368`).

## At a glance

| Day | Commits | Theme |
|---|---:|---|
| Sat 2026-10-24 | 2 | Part 3 scorer (L1/L2/L3), frozen validation set, GPU job stages |
| Mon 2026-10-26 | 2 | Tagging pool harvest, semiotic class set, tagging plan, pool resample from the audit |
| Tue 2026-10-27 | 2 | Encoding A tagging bake-off harness, seed-4 pins, logbook, EC2 run started |
| Sat 2026-10-31 | 1 | 425-row token gold mapped to the 14-type class set, Gemma 4 31B runs |
| Sun 2026-11-01 | 5 | Merge of teammates' work, then the big restructure into five components |
| Mon 2026-11-02 | 6 | the cluster docs, e2e training, first pynini WFST grammars, WFST + BERT experiments, MONEY spike |
| Tue 2026-11-03 | 4 | WFST grammars for all 12 fact classes, span eval, eval-set builder, all-class comparison |
| Wed 2026-11-04 | 1 (+ uncommitted) | Eval set v1 (1,218 rows), review page; then cleaning, hand-written mid-term rows, attacks |

---

## 0. What the project is

From `docs/architecture.md`:

> Part 3 asks for a text frontend for voice agents: raw agent text (Hinglish, Tamil-English, amounts, dates, IDs, names)
> in, speakable text out, so a TTS reads it right. This repo builds that frontend and the tooling around it.

From `AGENTS.md`: "Inter-IIT Tech Meet Part 3: a text frontend for voice agents (raw Hinglish / Tamil-English agent text -> tagged spans ->
spoken form for a TTS)."

The pipeline has three jobs: a **tagger** says what each span is and which language; a **normaliser** says how a span is spoken;
a **frontend pipeline** composes them and scores the whole thing. Everything below is the order in which those pieces, and the data and
evaluations around them, were built.

---

## 1. Commit index

All 23 commits, oldest first. `+/-` is lines added/removed. Files are counts from `git show --shortstat`.

| # | Date and time | Hash | Files | +/- | Subject |
|---:|---|---|---:|---|---|
| 1 | 2026-10-24 22:27 | `896f28e` | 55 | +7,292 | Add Part 3 TN scorer with public val items and GPU job stages. (root commit) |
| 2 | 2026-10-24 23:13 | `60d8cf4` | 35 | +2,274 / -628 | Restructure the scorer and ship a frozen sampled val set. |
| 3 | 2026-10-26 22:57 | `7452ac3` | 39 | +5,300 / -25 | temp commit, cheking out datasets |
| 4 | 2026-10-26 23:22 | `ac9de8b` | 7 | +257 / -129 | Resample the tagging pool from the audit keep-list. |
| 5 | 2026-10-27 22:05 | `e64f97f` | 25 | +3,419 / -61 | Add the Encoding A bake-off and seed-4 tagging regen. |
| 6 | 2026-10-27 22:16 | `251d54a` | 1 | +11 | temp commit |
| 7 | 2026-10-31 22:08 | `6503459` | 30 | +3,091 / -406 | Map the 425-row bench eval onto TAGGER_CLASSES with a spoken lang head. |
| 8 | 2026-11-01 01:33 | `261c49b` | 123 | +21,063 / -757 | temp commit |
| 9 | 2026-11-01 01:34 | `653d368` | merge | (92 files, +58,483 vs first parent) | Merge branch 'main' of https://github.com/ORG/rime |
| 10 | 2026-11-01 23:37 | `b814bc6` | 10 | +332 / -49 | WIP: harvest/tag tweaks before restructure |
| 11 | 2026-11-01 23:37 | `002b742` | 2 | +13 / -1 | Merge member_b/p3-tag-eval into main |
| 12 | 2026-11-01 23:54 | `b48e471` | 361 | +1,629 / -40,861 | Restructure into shared / dataset-generation / tagger / normaliser / frontend-pipeline |
| 13 | 2026-11-02 00:09 | `f125ffa` | 235 | +410 / -373 | holy refactor |
| 14 | 2026-11-02 01:51 | `7fca6f0` | 10 | +414 / -10 | Add the cluster docs + e2e training experiment (tagger, xlit, pipeline eval) |
| 15 | 2026-11-02 02:02 | `67e4640` | 36 | +6,105 / -6 | Add pynini WFST grammars (cardinal en/hi/ta, MEASURE n-best), abbreviation lexicon v0, WFST+BERT rerank plan |
| 16 | 2026-11-02 02:36 | `96a1546` | 22 | +2,226 / -3 | Run WFST + BERT rerank experiments, tagger/xlit training and pipeline test; add report |
| 17 | 2026-11-02 22:09 | `fa51db3` | 16 | +3,882 / -752 | Fix items bug (dropped replies), report hi-en separately, rewrite report with corrections and detailed experiments |
| 18 | 2026-11-02 23:51 | `10f87b8` | 17 | +2,323 / -2 | Add grammar build plan, fact inventory and MONEY grammar spike |
| 19 | 2026-11-03 16:46 | `c94018a` | 61 | +18,130 / -145 | WFST grammars for all 12 fact classes, deterministic fallback, real-data eval vs regex frontend |
| 20 | 2026-11-03 18:24 | `57fd3c3` | 8 | +124 / -229 | Document WFST grammars: design record, span eval, indexes |
| 21 | 2026-11-03 18:24 | `64d9547` | 21 | +2,088 / -2 | Add Part 3 eval set builder (Gemma 31B), drop p3_testset seeds, update AGENTS and test-set research notes |
| 22 | 2026-11-03 22:28 | `9a01f12` | 10 | +11,701 / -31 | Compare all 12 classes and Member B's BERT-tag pipeline with the WFST grammars; report v2 |
| 23 | 2026-11-04 21:03 | `3eaff28` | 22 | +4,261 / -98 | Eval set v1: full Gemma 31B build (1,218 rows, 1.5x), review sheet and browser |

Branch state at the time of writing: the history is linear. `origin/main` is at `f125ffa` (#13); local `main` is at `67e4640` (#15);
`member_a/tagger-wfst` (local and `origin`) is at `3eaff28` (#23). Commits #1 to #13 are therefore on `main`; #14 onwards are only on
`member_a/tagger-wfst` (and #15 is also local `main`).

---

## 2. Saturday 2026-10-24: the Part 3 scorer

### `896f28e` 22:27: root commit, "Add Part 3 TN scorer with public val items and GPU job stages."

Commit message body:

> English, Hindi, and Tamil only. Waveform tests run Whisper and IndicTranscribe, store both scores, and average them; TTS is OmniVoice;
> jobs are staged for AWS-style GPU queues.

What the commit contains (55 files, 7,292 lines, all new):

- **The problem material.** `ps.md` (969 lines, the problem statement), `Evaluation.md` (385 lines), `Rime.pdf`, `part3_research-1.pdf`.
  Today these live in `docs/reference/` (`ps.md`, `Evaluation.md`, `Rime.pdf`, `part3_research-1.pdf`); the move was done on 2026-11-01 (section 7).
- **Reading notes.** `research/` with `architectures.md`, `book_sections.md`, `glossary.md`, `scoring.md`, `text_normalization.md`,
  `track1_part3_literature_raw.md`, `track1_part3_reading_start.md`. Today in `docs/research/`.
- **The scorer package `scorer/`** (now `frontend_pipeline/eval/scorer/`):
  - `schema.py` (item and span schema), `seed.py` (822 lines, the hand-written verification overlay and its phenomena), `public_items.py` (497 lines, ingest of public corpora);
  - metric layers `l2.py`, `l3.py`, `numbers.py`, `normalize.py`, `report.py`, `human_sheet.py`;
  - `asr_judges.py` and `tts_omnivoice.py` (runtime), `systems/` (`identity`, `oracle`, `sarvam`);
  - `jobs/` (`run.py`, `pipeline.yaml`, `Dockerfile`, `s3_roundtrip.sh`) so each GPU stage can run as its own job;
  - tests `test_l2.py`, `test_l3.py`.
- **TTS tooling.** `scripts/omnivoice_{batch,infer,smoke}.py`, `scripts/setup_omnivoice.sh`, `data/enroll/hi_enroll.wav` (the reference voice for cloning).
- **Data.** `data/scorer/val.jsonl` (49 lines at this point), `human.jsonl`, `human_sheet.csv`.
- `plans/scorer.md` (142 lines) records the scorer decisions.

The scorer decisions as they stand in `docs/plans/scorer.md` ("Part 3 scorer (v4)"), quoted:

> Settled in the grill, then revised: **no Bhojpuri**. Languages are English, Hindi, Tamil, plus mixed `hi-en` / `ta-en`.

| Decision | Call |
|---|---|
| Ranking baseline | `sarvamai/sarvam-m` rev `01534a53c46f2788e392dbb3d994e0fa8f04d3fd`, Appendix C prompt, greedy, thinking **off**, no extra system message |
| Floor / ceiling (not ranking) | `identity` (raw text) and `oracle` (preferred rewrite) |
| Day-one layers | **L1** span F1 on every item. **L2** on every item. **L3** on every waveform item: OmniVoice TTS, then **both** Whisper-large-v3 and IndicTranscribe-core. Store `whisper_match` and `indic_match` separately; `match_mean` is their average |
| TTS | `k2-fsa/OmniVoice`, clone from `hi_enroll.wav` |
| Compute | Stages are separate jobs (`prepare` → `rewrite` → `tts` → `asr` → `score`) so AWS Batch / SageMaker / any GPU queue can run them |

L2 rule (same file): "After NFC / case / punct-strip / space-collapse: a span matches if any accepted reading is a contiguous substring of the rewrite."
Kill flags: `scale_change` (crore→million), `keep_source_error`, ID digit-sequence mismatch. L3 applies the same match to each ASR transcript.

### `60d8cf4` 23:13: "Restructure the scorer and ship a frozen sampled val set."

Message body:

> Clone can run L2 from data/scorer/val.jsonl; python -m scorer recreate rebuilds it from upstream dumps. Package layout is dataset / metric / systems / runtime / jobs.

- Regrouped `scorer/` into `dataset/` (`fetch.py`, `ingest.py`, `sample.py`, `seed.py`), `metric/`, `systems/`, `runtime/`, `jobs/`.
- Added `pyproject.toml` (the repo becomes installable with `pip install -e .`), `README.md`, `requirements/scorer*.txt`, `scripts/recreate_eval.sh`.
- Tests moved to a top-level `tests/` and extended: `test_ingest.py`, `test_sample.py`.
- **The frozen validation set.** From the README at this commit: "The repo ships `data/scorer/val.jsonl` (1,022-item baseline: 200 seeded rows from each public source + handwritten overlay)".
  Public sources: NeMo Hindi and English, Svara Hindi, Proteno Tamil and English; Kenpath is fetched for inspection only (no spoken gold). Sample seed **4**.
  Per `docs/plans/scorer.md`: "Reject a **corpus**, not a row"; the verdict table there lists which corpora are kept (NeMo HI/EN, Svara Hindi, Proteno Tamil/English)
  and skipped (Kenpath scoring, Kenpath `bho`, Google TN English because of an HTTP 403, and shubham-Bgs because it is "Systematically garbled").

### Baseline scores from this scorer (file `docs/reference/baseline.md`, committed two days later in `7452ac3`)

The baselines were scored on 24 and 25 October; the file was committed on 26 October. Quoted tables:

- **L1** ("Frozen val, 1,022 items, seed 5. ... Scored 2026-10-25 15:39 UTC on CPU"): overall class F1 **0.496** (`en|native` 0.393, `hi|native` 0.307, `ta|native` **0.848**).
  Its comment: "Tamil Kenpath is in-domain on Proteno-style digits and looks strong; English/Hindi NeMo over-splits and confuses MONEY with CARDINAL/DECIMAL."
- **L2** ("Scored 2026-10-24 20:23 UTC on `g6e.xlarge` (`(instance redacted)`)"): sarvam-m vs identity, native all **24.1%** vs 7.5% (+16.6 pp).
  English is worse than copying: "English is worse than copying: 238/404 English items came back Devanagari-only (those 373 spans match 0%). Hindi/Tamil are the actual TN lift."
- **L3**: table left empty, "_pending GPU TTS+ASR._"

Sources: `docs/plans/scorer.md`, `docs/reference/baseline.md`, `docs/reference/ps.md`, `docs/reference/Evaluation.md`, `docs/research/`.

---

## 3. Monday 2026-10-26: the tagging pool and the class set

### `7452ac3` 22:57: "temp commit, cheking out datasets" (39 files, +5,300)

The first commit of the **tagging** workstream. Contents:

- **`AGENTS.md`** (new, 33 lines). The conventions that still hold today, quoted from that version:
  "Seeds: harvest and scorer sample both use **4**. New RNGs go through `tn.harvest.rng.rng_for`, never the process-global `random`."
  "One class set (`tn/semiotic.py`). Language differences are span attributes ... not new classes."
  "JSONL: `ensure_ascii=False`, `sort_keys=True`."
  At this point the stated goal was "one shared semiotic tagger for English, Hindi, Tamil, and Bhojpuri"; Bhojpuri was dropped later.
- **The harvest pipeline `tn/harvest/`** (now `dataset_generation/data/harvest/`): `catalog.py`, `sources.py` (598 lines), `download.py`, `assemble.py`, `coarse.py`
  (cheap regex pre-tags), `inject.py`, `split.py`, `text.py`, `const.py`, `rng.py`; tests `tests/test_harvest.py`.
- **`tn/semiotic.py`** (333 lines), the closed class set. Its docstring: "One class set for all four languages. A class is added only when the tagger
  must know it to pick a reading that the span attributes cannot express". Language differences are carried as span attributes: `lang`, `agreement`, `suffix`, `style`.
  This later became the 14-type `TAGGER_CLASSES` (section 5).
- **`tn/tagging_prompt.md`** (456 lines), the first tagging prompt.
- **Plans and research.** `plans/tagging.md` (584 lines, the tagger annotation plan), `research/harvest_plan.md` (274), `research/code-mixed-text-sources.md` (255), `baseline.md` (147).
- **Scorer L1.** `metric/l1.py` (165 lines), `systems/lid.py`, `systems/wfst_tagger.py` (253 lines: sentence LID by script, then a NeMo / Kenpath `ClassifyFst`), `scripts/run_l1.sh`, `run_l3.sh`, tests `test_l1.py`, `test_semiotic.py`.

The harvest plan's target and filters (`docs/research/harvest_plan.md`), quoted:

> **Target.** One pool of **40,000** sentences (≤40 words), each with **coarse tags** so train / val / test can be carved later by stratified sampling. ...
> On top of that: a **50,000** unlabelled mix pool for token `lang` only.

Keep a sentence only if: 5 to 40 words; at least one of a digit, currency mark, `@`, clock `:`, slash date, script mix or a known ID shape; not a duplicate; not from `nemo_*`, `svara`, `proteno_*` or `handwritten`.
The tagging plan (`docs/plans/tagging.md`, as it reads now after its rewrite in `e64f97f`) states the principle "Never ask a model for Unicode `start`/`end` integers" (offsets are recovered by code) and defines the bake-off arms.

### `ac9de8b` 23:22: "Resample the tagging pool from the audit keep-list."

Message body:

> Drop L3Cube, HiNER, and en-only latin; weight remaining sources so mix cells keep their size while goat/gold sets (Tanglish, MUCS mixed, Dravidian latin) take more of each language-script quota.

- `tn/harvest/const.py`: the single 40k quota is replaced by explicit **slice × script quotas** (hi-en latin 7,400; hi-en mixed-deva-latin 5,000; ta-en latin 2,500; ta-en mixed-tamil-latin 1,700;
  bho 5,500; hi deva 2,500; ta tamil 1,500) and `POOL_TARGET = sum(...)`, which comes to 26,100. (The 26,100 is my sum of those numbers; the code computes it.)
- **`KEEP_CELLS`**: a manual audit keep-list of (slice, script, source, weight) with weight 3 = "goat/gold/lovely", 2 = "good", 1 = "ok". The comment lists what was dropped:
  "l3cube, hiner, en/latin (cucom+massive), hi/deva massive, hi-en/latin mucs, ta/tamil dravidian, ta-en mixed-deva-latin dravidian, ta-en mixed-tamil-latin dravidian."
- `LID_TAKE` (the unlabelled language-ID remainder) re-weighted to Tanglish 12,000, COMI-LINGUA 8,000, MUCS 8,000, CuCoM 6,000, Dravidian 6,000, MASSIVE 4,000, BHLTR 4,000, SETU 1,000.
- `AGENTS.md` gained the rule that survives today: "Pool sampling is `KEEP_CELLS` in `dataset_generation/data/harvest/const.py`".

The plan document (`docs/plans/tagging.md`) records the resulting pool: "Harvest already wrote **30,136** carriers (target was 40k; IndicCMix gated) and split them seed **4**: train 25,664 / val 1,494 / test 2,978."
Elsewhere (`experiments/LOGBOOK.md`, `fact_inventory`) the pool is cited as "the 109,731-row pool", and `docs/reports/wfst_bert_rerank_report` says "109,731 public code-mixed rows".
These two sizes come from different points in time and are not reconciled in the repo's text. See section 12.

Sources: `docs/research/harvest_plan.md`, `docs/research/code-mixed-text-sources.md`, `docs/plans/tagging.md`, `docs/dataset_generation.md`.

---

## 4. Tuesday 2026-10-27: Encoding A bake-off

### `e64f97f` 22:05: "Add the Encoding A bake-off and seed-4 tagging regen."

Message body:

> Park System 1, pin greedy decode with seed 4, and record runs in docs/LOGBOOK.md. Recreate the harvest pool and exp set with scripts/recreate_tn.sh.

- **`tn/tag/`** (now `experiments/tagger_bakeoff/`): `atomize.py`, `parse.py`, `prompt.py` (449 lines), `questions.py`, `suffix.py`, `report.py`, `run.py`, `sample.py`,
  `systems.py` (576 lines), `const.py`, plus the guideline `encoding_a.md` and `encoding_a_short.md`; tests `tests/test_tag.py` (364 lines).
- **Encoding A**: the model is shown numbered atoms and emits `[i, j)` index spans with class and language; code writes the character offsets.
  "System 1" (span-proposer encoders such as Clef/Laya) is parked; the primary arms are generative models.
- **Docs.** `docs/LOGBOOK.md` (the experiment ledger, created here), `docs/tagging.md`, rewritten `plans/tagging.md`.
- **Scripts.** `scripts/recreate_tn.sh` (harvest recreate + exp sample), `scripts/run_tag_exp.sh`.
- Pins, from the logbook entry "Encoding A harness (no GPU)": systems `dhee` (`dheeyantra/dhee-nxtgen-qwen3-indic`), `qwen` (`Qwen/Qwen3.5-27B`), `sarvam` (`sarvamai/sarvam-30b`),
  `gemma` (`google/gemma-4-31B-it`); decode `do_sample=false`, `num_beams=1`, `enable_thinking=false`, seed 4; ranking set `exp.jsonl` = 100 rows per language, harvest test never used.
  Result of that entry: "suite skipped (no CUDA / no torch). Regex unit suite only".

### `251d54a` 22:16: "temp commit"

One logbook entry, quoted:

> ### 2026-10-27 — Encoding A suite started (EC2 g6e.xlarge)
> - box: `(instance redacted)` `g6e.xlarge` L40S, `~/rime-tag`, not SageMaker
> - n / split: `data/tn/exp.jsonl` 400 (100/lang)
> - order: dhee → qwen → sarvam → gemma; HF hub cache wiped between models (129 GB free)
> - result: **in progress**. `python -m tn.tag run --system dhee` fetching weights as of 2026-10-27T16:43Z.
> - notes: laptop has no CUDA. First attempt never launched. HF_TOKEN unset (unauthenticated Hub). Gemma 4 may fail if gated.

The logbook holds **no completion entry** for that suite. `experiments/README.md` gives its status as "run 2026-10-27; windowed codec won on the 425 gold", i.e. the
tagger work moved on to the windowed-index codec after the 31 October comparison (section 5).

Sources: `docs/plans/tagging.md`, `experiments/LOGBOOK.md`, `docs/tagger.md`, `experiments/README.md`.

---

## 5. Saturday 2026-10-31: 14 tag types and the 425-row token gold

### Context (not Member A's work)

Member B's `bench_tag` (commits `17c5255`, `a192a1c`, 2026-10-31 18:01 and 18:02) is an LLM word-tagging benchmark over 425 replies (235 synthetic, 190 real, 8,477 tokens) with 13 labels
(HI/EN/TA/AMT/...). The logbook records his run 4 (SageMaker job `p3-tag-2026-10-23-22-28-33`): "Gemma 31B token acc 97.6 ... exact 70.6%".

### `6503459` 22:08: "Map the 425-row bench eval onto TAGGER_CLASSES with a spoken lang head."

Message body:

> HI/EN/TA/O split by context, every token gets hi/en/ta for surrounding-speech, and 5 lakh acres is MEASURE. Prompts are shorter and state the lang head.

What changed (30 files):

- **`tn/tag/from_bench.py`** (479 lines) with `tests/test_from_bench.py` (157 lines): remaps the 13-label gold onto **`TAGGER_CLASSES` (14 types)** plus a per-token **`lang`** head
  (hi/en/ta, the language the span is *spoken in*). This is the origin of the class set in `docs/tags.md`, and of today's
  `dataset_generation/data/token_gold_425/from_bench.py`. Rule changes recorded in the logbook: UPI handles map to `EMAIL`; durations (`2 hours`, `15 minute`) are `MEASURE`; `Txn`/`AC`/`A/C` are `PLAIN`.
- **Prompts rewritten and shortened**: `tn/tagging_prompt.md` (about 459 lines changed, net deletions), `tn/tag/encoding_a.md`, `encoding_a_short.md`; new `encoding_a_lines.md` (line-per-atom template) and
  `encoding_a_slot.md` (slot-decode probe).
- `bench_tag/` (the teammate's benchmark) is brought into the tree alongside: label guide, README, results, runner `run_endpoint.py`, `tag_eval_sm.py`, `tagger_prompt.py`, `tagging_rules.py`, fewshot and eval files, `launch_tag.py`.
- `AGENTS.md` and `docs/tagging.md` updated.

### The 31 October runs (committed in `261c49b` on 1 November; logbook entries dated 2026-10-31)

All quoted from `experiments/LOGBOOK.md`.

**Gemma 4 31B on the remapped bench_tag (14 types)**, windowed index codec, k=8 few-shot, endpoint greedy, thinking off:
usable 100%, token_acc **98.3**, word_class 98.6, fact_f1 92.9 (repaired 93.4), name_f1 94.6, exact_item 75.5; 1215/1215 ok; wall 50.1 min.
"Weakest class LETTERS F1 70 (acronym vs brand; Hindi `din` collided with DIN)."

**`encoding_a_lines` on a 30-row probe** (59 "needles"): v1 cover 30/30, needles **53/59**; v2 (definitions + long RANGE) **55/59**.
Misses named in the entry: `bho_roman` (III inside ABBREVIATION), `hi_switch` "Last week" DATETIME, `ta_combo_paren` ArunVj NAME.

**Our atom-lines vs the teammate's token-window codec on the 425 gold** ("UPI→EMAIL, ours vs token-window"):

| | prompt | requests | class | lang | both | exact rows |
|---|---|---:|---:|---:|---:|---:|
| ours | `encoding_a_lines.md` atom `[i,j)` lines, 4 shots | 425 | 94.0% | 76.8% | 72.8% | 25 |
| theirs | windows 10 / overlap 3, `<index> LABEL lang`, 8 few-shot | 1215 | **98.5%** | **90.7%** | **89.7%** | 143 |

**Decision recorded in `docs/tagger.md`:** "**425-row token gold** uses the windowed index codec, not Encoding A atoms. Gemma 4 31B on 2026-10-31: class 98.5% / lang 90.7% windowed vs 94.0% / 76.8% atom lines. Stay on windows for this eval."

**Gemma 4 31B, duration MEASURE + Encoding A mix** (dated 2026-11-01, incomplete): "1215 windows, **770 ok / 445 error** (vLLM dropped; 442 connection refused). usable **61.6%**. ... **Not comparable** to 98.5/90.7."

Sources: `experiments/LOGBOOK.md`, `docs/tagger.md`, `docs/tags.md`, `dataset_generation/data/token_gold_425/`.

---

## 6. Sunday 2026-11-01 (early hours): saving and merging

- **`261c49b` 01:33, "temp commit"** (123 files, +21,063). A checkpoint of the working tree: the 31 October logbook entries above; `bench_tag` endpoint outputs (`out_endpoint/*.jsonl`, `*.score.json`);
  the teammate's `llm_tagging_eval/` folder and `llm_tagging_eval 2.zip`; `research/prompt_probe/punct.jsonl`; updates to the bench prompts and rules and to `AGENTS.md`/`README.md`.
- **`653d368` 01:34, merge** of `origin/main` into the local branch. Its second parent is `9f9cb80` ("Merge pull request #1 from ORG/member_b/p3-audio-bench"), which in turn contains
  PR #3 `member_b/p3-frontend`. This brought the teammate's work onto the line: `bench_asr/` (audio benchmark), `frontend/p3/` (Part 3 markup, renderer v2.1/v3, templates, evals) and the heads ablation.
  (92 files, +58,483 lines relative to the first parent.) No new authorship by Member A, but this is the commit that put all of it in one tree.

---

## 7. Sunday 2026-11-01 (evening): the restructure

### `b814bc6` 23:37: "WIP: harvest/tag tweaks before restructure"

Small adjustments (10 files, +332/-49): `tn/harvest/const.py` and `sources.py`, `assemble.py`, `tn/tag/sample.py`, tests, and a viewer `scripts/view_bench425_v2_partial.py` (279 lines).

### `002b742` 23:37: "Merge member_b/p3-tag-eval into main"

Merges the teammate's `member_b/p3-tag-eval` (its own head `086c491`) into `main`. Changes: `AGENTS.md`, `docs/LOGBOOK.md` (+12 lines).

### `b48e471` 23:54: "Restructure into shared / dataset-generation / tagger / normaliser / frontend-pipeline"

361 files, +1,629 / -40,861. Commit message, quoted in full:

> - each component owns data/ (datasets + the scripts that build them) and eval/
> - whole-pipeline evals (scorer, audio bench, new text e2e) live in frontend-pipeline/eval
> - p3 library: generated p3lib.py replaced by an ordered-layer loader (normaliser.p3lib)
> - delete stale: llm_tagging_eval, tagging_eval, notebook builders, duplicate p3lib/p3score/eval copies
> - paths via shared/paths.py; hyphenated folders mapped to importable names in pyproject
> - docs: architecture, maintaining, per-component maps, READMEs, AGENTS

This is the commit that creates the layout the project has today (`docs/architecture.md`): `shared/`, `dataset_generation/`, `tagger/`, `normaliser/`, `frontend_pipeline/`.
Of the changes, 84 were deletions: the `llm_tagging_eval/` copy (38 files under `build/` alone), the `tagging_eval` notebook, generated notebook builders (`main_cells.py`, `build_notebooks.py`)
and duplicate `p3lib`/`p3score` copies under `frontend/p3` and `bench_asr/code`. Moves are recorded as renames; 119 files moved with 100% similarity.
Documents created: `docs/architecture.md`, `docs/maintaining.md`, `docs/shared.md`, `docs/tagger.md`, `docs/normaliser.md`; `docs/README.md` modified. (`docs/dataset_generation.md` and `docs/frontend_pipeline.md` were added in the next commit, `f125ffa`.)
The "Pre-restructure paths" table in `docs/maintaining.md` maps each old path to its new one. Research and plans moved into `docs/research/`, `docs/plans/`, `docs/reference/`.

The component rules this commit set (quoted from `docs/maintaining.md`):

> 1. Does it fetch, assemble, clean or generate a dataset? → that component's `data/` (script **and** output location).
> 2. Does it score something? → the owning component's `eval/`. Only whole-frontend scoring goes to `frontend_pipeline/eval/`.
> 3. Is it used by two or more components and has no model/dataset/score of its own? → `shared/`.
> 4. Is it a one-off run that answers a question (bake-off, ablation, probe)? → `experiments/<name>/` ...; promote the winner into a component.
> Never import "up" the diagram in `architecture.md`: `shared` imports nothing from the other four; `normaliser` and `tagger` do not import `frontend_pipeline`

---

## 8. Monday 2026-11-02: from refactor to WFST grammars

### `f125ffa` 00:09: "holy refactor"

235 files, +410/-373, almost all renames. Message body:

> - dataset_generation / frontend_pipeline: underscore names, no package mapping
> - experiments/: tagger_bakeoff, tagger_prompt_probe, tagger_heads_ablation + experiments/LOGBOOK.md
> - token_gold_425 data moved to dataset_generation/data (runners stay in tagger/eval)
> - docs, README, AGENTS updated (experiments rule)

It fixed the hyphenated folder names from the previous commit, created `experiments/` (a place for one-off runs that components never import) and moved the ledger to `experiments/LOGBOOK.md`.
This is the last commit that exists on `origin/main`.

### `7fca6f0` 01:51: "Add the cluster docs + e2e training experiment (tagger, xlit, pipeline eval)"

Message body:

> - docs/cluster.md: sandbox rules, shared models/data, env recipe; AGENTS rule for GPU cluster
> - experiments/frontend_train_e2e: run.py (tagger/xlit/eval), cluster_sync.sh, cluster_job.sh
> - train_heads: N_*/FREEZE_EMB env, bf16 dtype fix; xlit: offline Aksharantar; p3lib loader: opt-in xlit

- **`docs/cluster.md`** (the GPU cluster guide; the batch recipes, queues, limits, "Rules that bite"). Section 8, added here, is "Working rules for agents (Member A's account `user`, set 2026-11-02)":
  write only inside `.../workdir/member_a/`; explore shared models/data before uploading anything (the cluster has no internet); debug-queue smoke test (free, 30 min) then the `standard` queue; never compute on login nodes; ~3.9 credits per GPU-hour.
  `AGENTS.md` gained the matching rule: "to run anything on it, read `docs/cluster.md` first and follow its 'Working rules for agents'".
- **`experiments/frontend_train_e2e/`**: `run.py` (stages tagger / xlit / eval), `cluster_sync.sh`, `cluster_job.sh`.
- Fixes to existing code: tagger-heads training (`N_*`/`FREEZE_EMB` env vars, a bf16 dtype fix), transliteration using the offline Aksharantar copy, and an opt-in xlit in the p3lib loader.

Result (logbook "train tagger + xlit on the cluster, test the composed frontend (frontend_train_e2e)", jobs 147634 smoke and 147637 `standard`, 1x A100, 43 min):
V1 one-head MuRIL tagger eval reply score 99.28, fact F1 96.14, name F1 92.96 in 2.0 min; V3 two-head 99.18 / 95.70 / 92.80 in 15.6 min.
Pipeline reply score / fact accuracy: "oracle 100/100, lookup 82.32/84.85, MuRIL V1 + xlit **97.40/99.31**, V3 + xlit 97.29/99.13". xlit dev word accuracy: Aksharantar hi 53.6, ta 67.6; unseen names hi 76.1, ta 64.8.
Note from the entry: "xlit changes nothing in this eval (97.40 vs 97.28 without): the scorer checks facts and names only".

### `67e4640` 02:02: "Add pynini WFST grammars (cardinal en/hi/ta, MEASURE n-best), abbreviation lexicon v0, WFST+BERT rerank plan"

36 files, +6,105. Message body:

> - normaliser/wfst: numbers (exact vs p3lib on 81k values), measure prototype, n-best API, tests
> - normaliser/data: NeMo/Kenpath tables (Apache-2.0) + lexicon (titles, acronyms, mined caps/lower stats), normaliser/lexicon.py
> - docs/plans/wfst_bert_rerank.md, experiments/wfst_vs_bert_rerank (README + zero-shot PLL probe), LOGBOOK entry

- **`normaliser/wfst/`** begins: `numbers.py` (cardinals en/hi/ta as pynini FSTs), `measure.py` (prototype), `nbest.py`, `tables.py`, tests.
  Logbook: "`normaliser/wfst` cardinals (en/hi/ta) match `p3lib` readings exactly on 81k checks; lexicon v0: 185 acronyms, 75 title rows".
- **`normaliser/data/`**: NeMo/Kenpath tables (Apache-2.0, with `NOTICE`) and the abbreviation lexicon (`acronyms.tsv`, `titles.tsv`, mined `acronym_stats.tsv`), loader `normaliser/lexicon.py`.
- **`docs/plans/wfst_bert_rerank.md`**: quoted idea: "The tagger says *what* a span is. A grammar (pynini WFST) then lists *every* way to say it; the hand weights give a ranked list, top-k = 5.
  Where the list has a real choice, a context scorer re-ranks it using the surrounding words."
- **Zero-shot probe** (logbook "zero-shot MuRIL pseudo-log-likelihood over WFST n-best (MEASURE probe)"): Hindi sentence → Hindi reading first;
  both English sentences ranked a Devanagari / mixed candidate first (e.g. "five किलोमीटर" over "five kilometer"). Conclusion: "zero-shot MLM scoring has a script bias and is not usable as-is".
  Also exposed NeMo table issues (`m -> M`, singular "minute"/"kilometer" for any count).

### `96a1546` 02:36: "Run WFST + BERT rerank experiments, tagger/xlit training and pipeline test; add report"

22 files, +2,226. Added `experiments/wfst_vs_bert_rerank/` (`items.py`, `rerank.py`, `e0_coverage.py`, `e6_abbrev.py`, `cluster_job.sh`, `make_report.py`, `results/`) and
`docs/reports/wfst_bert_rerank_report.pdf` (+ `.html`). The experiments were run on the cluster in the `debug` queue (smoke job 147707, run 147712, A100, 6 min 34 s).
Scorers compared: A0 type prior, A1 MuRIL pseudo-log-likelihood, A2 cross-encoder, A3 span head, A4 Qwen3-4B zero-shot, A5 prior + w·A2, plus E7 (context window) and E8 (punctuation removed).
"Reduced from the planned 30,000 replies because the standard queue was full." First-version headline numbers (later retracted, see next commit): "E7 window 0 **84.7** (+5.1 vs A0)".
E0 grammar coverage finding that survived: "201 of 1,155 eval facts fully covered".

### `fa51db3` 22:09: "Fix items bug (dropped replies), report hi-en separately, rewrite report with corrections and detailed experiments"

16 files, +3,882/-752. Corrects the report of the previous commit. The logbook entry is titled "CORRECTION to the reading-language scorer entry below (items bug, free ta-en items)". Quoted:

> what was wrong: (1) `items._spans` counted NAME and ABBR spans as facts, so every reply with a name or a title failed the spans == facts check and was dropped: 451 of 1,155 eval facts, and eval items 554 -> 929, train items 12,927 -> 25,519 after the fix.
> (2) 353 of the 929 eval items are Tamil-English whose gold is always English by the eval spec (`.en` only), so overall numbers were inflated; the primary metric is now the 576 Hindi-English eval items.

Corrected results (job 148310, `debug`, A100, 10 min 56 s): on the 576 Hindi-English eval facts, always-Hindi prior **66.7** [62.8, 70.3]; A2 cross-encoder 70.3 (+3.6, paired CI +0.9..+6.3);
A3 span head 70.8 (+4.2, +1.6..+6.8); window 0 / 3 / 6 = 66.7 / 68.8 / 68.9; MuRIL tagger language head V1 70.1, V3 69.8.
Retracted explicitly: "window 0 +5.1 vs prior driven by TIME", "tagger language head worse than the prior on every type", "A4 at chance". The first run's raw files were kept in `results/superseded_v1/` for transparency.
`docs/reports/wfst_bert_rerank_report.pdf` was rewritten as v2, with a correction notice, datasets and why, and per-experiment background / hypothesis / setup / results / inference.
Headline of the report: "Grammar coverage is the biggest gap. Only 201 of 1155 eval facts (17%) are fully covered by a WFST (plain integers)."

### `10f87b8` 23:51: "Add grammar build plan, fact inventory and MONEY grammar spike"

17 files, +2,323. Message body:

> - docs/plans/grammar_build_plan.md: evidence-based priorities, staged architecture, per-class specs, tests, data needs, schedule
> - experiments/fact_inventory: frequency, format concentration and reading width per fact type
> - experiments/grammar_spike_money + normaliser/wfst/money.py: factored PARSE -> NUMBERS -> CURRENCY grammar; 0 accepted-set mismatches on 1,892 values, 270 of 304 eval amounts covered (rest out of scope)
> - nbest: stage pipelines composed left to right; LOGBOOK entries; 158 tests pass

- **Fact inventory** (logbook): eval facts amount 304 (26%), num 214 (19%), id 210 (18%), date 196 (17%), time 183 (16%), pct 32, upi 16. Accepted readings per fact (mean/max): amount 26/54, date 61/109, time 17/27, pct 12/18, num 3/5, id 5/7.
  Note: "The eval has no MEASURE facts ... while real text and the gold have many."
- **MONEY spike** (logbook "factored MONEY grammar vs the reference accepted set"): "**0 accepted-set mismatches on 1,892 values**; the canonical reading of hi, en and ta is always at cost 0." Monolithic FST 269,064 states and 9.7 s compile; staged 42 + 8,780 + 172 states, 1.7 s, 1.26 ms per fact.
  After fixing three parse gaps: "**270 / 304 identical, 0 parse failures**". This fixed the design: staged FSTs composed with the input.
- **`docs/reports/tn_testset_research.md`** (472 lines, new): "Part 3 test set: datasets, synthesis and scoring", dated 2026-11-02. Its short answer, quoted:
  > 1. **No public dataset meets the requirement.** ... 2. **The gold must be an acceptor, not a list.** ... A 10-digit phone number has about **25,000** accepted readings in one language pair ...
  > 3. **Build it fact-first.** Sample the facts from a coverage grid. Have an open LLM write the reply *around* placeholders. ... 4. **Headline score = the official rule, run by machine.**
  Sections: requirements (§1), existing datasets (§2), what the repo has (§3), building the set (§4), scoring (§5), plan (§6), risks (§7).

Sources: `experiments/LOGBOOK.md`, `docs/plans/wfst_bert_rerank.md`, `docs/plans/grammar_build_plan.md`, `docs/reports/wfst_bert_rerank_report.{pdf,html}`, `docs/reports/tn_testset_research.md`, `docs/cluster.md`, `experiments/*/README.md`.

---

## 9. Tuesday 2026-11-03: grammars for every class, and the eval set

### `c94018a` 16:46: "WFST grammars for all 12 fact classes, deterministic fallback, real-data eval vs regex frontend"

61 files, +18,130 / -145. The largest functional commit.

**The change of ground truth first.** The earlier plan used the 500 agent-written replies and the p3 markup, now declared obsolete. The note at the top of `docs/plans/grammar_build_plan.md`:

> **Update 2026-11-03 (read first).** ... (1) the test bed is the **real, Gemma-tagged `gemma_v1` data** ... grammars are developed on its `dev` split and measured once on `test_in` / `test_b` / `test_c`.
> (2) **MEASURE always includes the unit**. (3) Real formats have a far heavier tail than the eval suggested ... so grammars are **compositional** and a **deterministic fallback** guarantees a reading for every span ...
> (4) **Generate then truncate by weight** ...

`gemma_v1` is Member B's Gemma-labelled data (411,498 rows; prompt v3e; splits train / dev / test_in / test_b / test_c; on the cluster `workdir/member_b/rime-train/out/train/`); this commit only consumes it.

**What was built** (module map from `docs/wfst_grammars.md`):

| module | tags | approach |
|---|---|---|
| `numbers.py`, `numwords.py` | shared | FSTs: cardinals en/hi/ta, decimals, digit-by-digit, ordinals, half/quarter words |
| `cardinals.py` | CARDINAL | FST stages + piece parser: commas, signs, decimals, leading zero codes, glued suffixes, lists, `24/7`, native scale words |
| `money.py` | MONEY | 4 stages PARSE, NUMBERS, CURRENCY, UNITS; currency marks/words in 3 scripts; scale words, paise, per-unit prices |
| `clock.py` | DATETIME | 12h/24h, AM/PM, baje/மணி/hrs, quarter words (साढ़े/सवा/पौने), period words |
| `dates.py` | DATETIME | bare years (about 30% of real DATETIME), numeric/ISO/expiry dates, named months, ordinal days, language-switch stage |
| `measure.py`, `percent.py` | MEASURE | number + unit from `measure_units.tsv` (82 rows), percent, durations, compounds (km/h), Hinglish unit spellings |
| `ordinals.py` | ORDINAL, FRACTION | `1st`, `21वीं`, `3வது`, `a/b`, glyph fractions, mixed numbers |
| `ranges.py` | RANGE | splits at the dash, propagates a shared unit/currency/scale, reuses the other grammars |
| `codes.py` | PHONE, EMAIL, ID | digit-by-digit with grouping alternatives, +91, email parts, UPI, vehicle/PAN/IFSC-style, X-masks, hashtags |
| `letters.py` | LETTERS, ABBREVIATION | spelled capitals, lexicon policy (spell vs word), titles |
| `api.py`, `prep.py`, `fallback.py` | all | registry, prepare, fallback, no-leak guard |
| `compile.py` | all | `python -m normaliser.wfst.compile`: size and FAR export |

One entry point: `normaliser.wfst.api.normalise(tag, text, lang, k) -> Result`. Flow: `text -> prep.prepare -> grammars for the tag (n-best merged) -> deterministic fallback -> no-leak guard -> Result`.
Design points from `docs/wfst_grammars.md` §2: weighted lattice truncated by cost ("`15/03/2027` has 145 readings; the top five are natural"); staged FSTs composed with the input; pure-Python k-best for PHONE/EMAIL/ID/LETTERS/ABBREVIATION;
"Fallback + guard, not 'grammar must cover everything'"; the cost scheme "is the single knob".
Data tables added: `measure_units.tsv` (82 rows), `months.tsv` (78), `titles_extra.tsv` (30). Per-grammar tests: `test_clock`, `test_dates`, `test_measure`, `test_ordinals`, `test_ranges`, `test_codes`, `test_letters`, `test_api`, extended `test_money`.

How it was built (`docs/wfst_grammars.md` §3): "Six subagents built clock, dates, measure+percent, ordinals, ranges, codes+letters on the `dev` split, each with its own tests; money and cardinals were reworked by hand."

**The span eval `frontend_pipeline/eval/spans/`** (`load.py`, `coverage.py`, `systems.py`, `checks.py`): a span is "a maximal run of tokens with one grammar tag in a `gemma_v1` row". `coverage.py` is the dev loop
(`python -m frontend_pipeline.eval.spans.coverage --split dev --tags MONEY --show MONEY`). Systems: `wfst`; `regex` (Member B's p3 renderer, no tags); `regex_tagged` (his renderer with the Gemma tag).
No gold spoken forms exist for real data, so metrics are proxies: grammar-proper %, leaks, value-kept, ms per span.

**The run** (`experiments/wfst_grammar_run/`, logbook entry "wfst_grammar_run (grammars on real Gemma-tagged data, vs Member B's regex frontend)"), held-out `test_in`+`test_b`+`test_c`, 11,265 spans, seed 4:

> result: wfst grammar-proper 9.5% -> 91.1% overall; 0 leaks, 100% of spans read (fallback). Per tag after: RANGE 85.5, MONEY 84.5, MEASURE 86.9, DATETIME 90.8, PHONE 96.6, EMAIL 98.1, ID 91.7, ORDINAL 92.3, CARDINAL 96.5, LETTERS 90.2, ABBREVIATION 94.3
> vs regex (value-kept proxy, wfst vs regex/regex_tagged): RANGE 95.4 vs 15.7/15.7, MONEY 81.4 vs 59.7/64.5, MEASURE 98.8 vs 88.7/86.0, CARDINAL 99.2 vs 93.9/95.8; regex parses more RANGE/MONEY/DATETIME but reads ranges as dates; regex 1-4 leaks, no LETTERS/ABBREVIATION; regex 20-100x faster; MONEY/RANGE ours over the 10 ms budget

Other additions in this commit:
- **`docs/tags.md`** (new, 57 lines): the written tag set, 14 types, with the decision order and `lang` rules (see section 13).
- **Report** `docs/reports/wfst_grammars_real_data.pdf` (+ `.html`), generated by `experiments/wfst_grammar_run/make_report.py`. Also `date_readings.py` and `results/date_readings.md`.
- **Policy decisions**: `docs/reports/tn_testset_research.md` §4.5 "Policy decisions (frozen 2026-11-03)", seven decisions on how Appendix B is read in this commit (1 "Digit grouping ignores the written spacing", 2 "Consecutive digits stay in one language",
  3 time-of-day words, 4 "Masked digits `XXXX4521`: only the spelled form", 5 four-digit runs read as pairs, 6 scale words and Indian vs Western grouping, 7 Tamil register). Decisions 8 to 10 were added in `64d9547`.
- A first draft of an eval-set seed selector `dataset_generation/data/p3_testset/` (removed by `57fd3c3` about 1 h 38 min later).
- `AGENTS.md`, `docs/architecture.md`, `docs/dataset_generation.md` (new "Current vs obsolete" section), `docs/cluster.md` updated.

### `57fd3c3` 18:24: "Document WFST grammars: design record, span eval, indexes"

Also deletes the `p3_testset/` draft from `c94018a`. New `docs/wfst_grammars.md` (119 lines): contract, design decisions, module map, how it was built, the span eval, results, gaps, reproduction commands. Index links added in `docs/README.md`, `docs/normaliser.md`, `docs/frontend_pipeline.md`.
Quoted from its Gaps section, which remains the standing list of open items: "No gold spoken forms; naturalness unmeasured. ... Only 4 of 10 modules export FARs ... Latency: MONEY about 23 ms and RANGE about 25 ms per span warm (budget 10 ms) ...
**Native-speaker review needed:** Tamil quarter words (கால், முக்கால்) ... Hindi years 1100-1999 ... English 'dash' vs 'hyphen'".

### `64d9547` 18:24: "Add Part 3 eval set builder (Gemma 31B), drop p3_testset seeds, update AGENTS and test-set research notes"

21 files, +2,088. The builder `eval_set/`, designed in `eval_set/PLAN.md` (158 lines). Quoted goal:

> About **800 replies (400 hi-en, 400 ta-en), each at most 40 words**, built and annotated by **Gemma 4 31B** on the cluster. The set has two jobs: the **test set for the whole Part 3 pipeline**; the source of the **50 + 50 mid-term** submission.

Principles (§2): independent of our system; "Gemma writes everything; code decides the values" (amounts, IDs, traps and abbreviations are sampled or catalogued by code and inserted through placeholders);
hard cases from the domain, not the PS list; seed examples on every call; mechanical diversity.

What exists in this commit: `const.py`, `samplers.py` (facts in real Indian formats), `traps.py` (28 traps), `abbreviations.py` (112 rare-but-valid abbreviations), `select_seeds.py`, `briefs.py`, `prompts.py` (WRITE, NORMALISE, FIX, CHECK),
`llm.py` (stdlib vLLM client with a response cache and a fake backend), `validate.py`, `run.py` (stages `prepare write assemble tag normalise check export`), `jobs/{build.sh,serve_vllm.py,sync.sh}`, tests.
Slices (§3): `real`, `legacy`, `grid`, `trap`, `abbr`. Splits (§7): `midterm` 20%, `dev` 30%, `test` the rest.
The commit message says "drop p3_testset seeds", but the actual deletion of `dataset_generation/data/p3_testset/` (added in `c94018a`) is in `57fd3c3`, made at the same minute. This commit adds policy decisions 8 to 10 to `docs/reports/tn_testset_research.md` ("Hundred" for four-digit runs ending 00; `#` in IDs optional; off-policy script rows stay in test) and an "Update 2026-11-03" paragraph pointing at `eval_set/PLAN.md`.

**Validation runs, 2026-11-03, the cluster debug queue** (`eval_set/PLAN.md` §7b, quoted): ten runs, "Each run builds a sample through every stage with the real Gemma 4 31B; every row was then read by hand."
Smoke 1 (0 rows): "vLLM needs `ninja` on PATH"; smoke 3 (30 rows): "the Gemma critic was right only half the time: it now only transcribes, and code compares"; sweep 10 (280 rows): 278 annotated OK.
"Generation runs at about 100 rows per 6 minutes once vLLM is up, so a full 800-row run takes about 50 minutes."

### `9a01f12` 22:28: "Compare all 12 classes and Member B's BERT-tag pipeline with the WFST grammars; report v2"

10 files, +11,701 (mostly `results/final_all.json`). `frontend_pipeline/eval/spans/bert.py` (new): both frontends driven by the **predicted** tags of Member B's MuRIL V2 tagger (his preds copied from the cluster
`.../out/models/v1/{eval,test,test_c}_preds_V2_s1234.jsonl`), scored per gold span. `checks.py` extended so the content-kept check covers every class except LETTERS and ABBREVIATION.
Logbook entry (quoted in part):

> Tagger vs gold spans: exact 96.4%, other extent 1.1%, other class 0.7%, missed 1.6%
> result (parsed % / content kept %, our grammars on BERT tags vs his pipeline): RANGE 87.3/94.4 vs 100/69.4, MONEY 86.1/81.8 vs 99.4/74.2, MEASURE 86.5/98.4 vs 92.6/67.7, DATETIME 88.1/97.1 vs 99.8/44.4, ORDINAL 91.2/88.9 vs 96.1/75.6, CARDINAL 95.1/98.2 vs 97.6/95.4, ID 90.4/99.7 vs 98.3/99.9, PHONE 96.6/100 vs 100/100, EMAIL 97.3/89.2 vs 100/89.6; LETTERS spelled 97.9% (ours) vs 1.0% (his, kept as written 97.6%); ABBREVIATION expanded 67.8% vs 0%
> notes: EMAIL is mostly @handles in real data, so the systems tie there. Checks are proxies (no gold spoken forms). First attempt of the EMAIL check demanded "at" for bare handles (unfair to him): fixed and rerun before these numbers.

Report `docs/reports/wfst_grammars_real_data.pdf` regenerated (v2). One unresolved text difference: the report says "879+ tests", `experiments/wfst_grammar_iter/README.md` says "796 tests green"; they likely count different sets of tests (not checked).

### Uncommitted that same day: `wfst_grammar_iter` (logbook entry dated 2026-11-03)

See section 11.

Sources: `docs/wfst_grammars.md`, `docs/plans/grammar_build_plan.md`, `docs/reports/wfst_grammars_real_data.{pdf,html}`, `docs/tags.md`, `docs/reports/tn_testset_research.md`, `eval_set/PLAN.md`, `experiments/LOGBOOK.md`.

---

## 10. Wednesday 2026-11-04: eval set v1

### `3eaff28` 21:03: "Eval set v1: full Gemma 31B build (1,218 rows, 1.5x), review sheet and browser"

22 files, +4,261 / -98. Message body:

> - eval_set: 1.5x oversampling for cleaning, heard-transcription + part-wise recheck of readings (code decides, Gemma verdicts stored only), policy filter, diversity rounds, ID augmentation, review.csv + midterm export
> - eval_set/data/v1: job 150009 output (final.jsonl, review.csv, stats.md, midterm/), README with provenance and review guide
> - eval_set/review.html: offline review page (colour-coded spans, readings on hover, per-row/per-span review, JSON export/import)
> - AGENTS.md, shared/paths.py: point at the v1 data

- **The run:** the cluster job **150009**, 1 h 11 min, producing **1,218 rows** (1.5x the 400 + 400 target, to leave room for cleaning). Model `google/gemma-4-31B-it`, greedy, seed 4, thinking off.
  Tags used Member B's prompt v3e. Prompt sha1s as recorded in the data README: WRITE `315ba4e711`, NORMALISE `072cc12f2b`, CHECK `7d56ee1589`, RECHECK `bd277570c5`.
- **The reading check** (`eval_set/PLAN.md` §6): Gemma transcribes each reading back to a written value (`heard`) and **code** compares it with the gold; a mismatched ID, phone or amount gets a second, step-by-step transcription (`RECHECK`),
  and code joins or sums the parts. "A reading is dropped only if both looks disagree with the gold. Gemma's own verdicts are stored, never applied."
- **`eval_set/review.html`**: a standalone page to review rows, with colour-coded spans, readings on hover, verdicts per row and per span, and JSON export/import. `eval_set/validate.py` grew from 178 to 440 lines (hard checks and soft flags).
- Slice counts: see `eval_set/data/raw/stats.md` (real / legacy / grid / trap / abbr per pair).

---

## 11. Wednesday 2026-11-04 and Tuesday 2026-11-03: uncommitted work in the working tree

These changes were not committed when this document was written (`git status`): they exist only on disk. They are listed so nothing is lost; commit them to make them durable.

### 11.1 `experiments/wfst_grammar_iter` (logbook entry dated 2026-11-03)

**Question** (README): "How far can the WFST grammars be improved on the whole-pipeline eval (Member B's eval v2), without fitting them to that eval?"
Inputs: the frozen outputs of Member B's eval v2 run `v1` on the cluster (`labels.json`, `xlit.json`, `texts_ours.json`); the `wfst` texts regenerated from the working tree.
**Anti-overfitting protocol** (README): a `split.py` is described as splitting eval_v2 once by `md5(id)` (that file is not in the folder on disk; the folder holds `audible.py`, `run.sh`, `README.md`, `__init__.py`): dev (even last hex digit, 556 replies) and held (odd, 532); all tuning on dev; held scored once at the end.
Changes allowed only if they fix a class of behaviour the policy defines, with tests written from the policy.

Result (quoted from the README table): reply score dev 95.0 → 97.0, held 93.5 → 95.3; facts dev 95.4 → 98.1, held 93.8 → 96.5; replies with an audible artefact dev 88 → 4, held 76 → 5.
"`ours` stays at 96.2 / 96.5 (dev) and 95.4 / 96.5 (held). ... Whole eval: wfst 96.1 vs ours 95.8 reply score; paired ours − wfst −0.4 points (CI −1.2 to +0.5), where it was +1.5 before. Appendix B strict 89.2 → 95.9 (ours 92.4)."
Regression check on the real-span benchmark: parsed share equal or higher for every class (MONEY 84.5 → 87.6), leaks 0.
Six general changes, with tests in `normaliser/wfst/tests/test_glued_and_separators.py` (new, untracked): (1) `api.normalise` retries when no grammar parses the whole span (glued case suffix split off, `H.MM` with MM > 12 as a time, comma-separated facts split);
(2) a bare `L` after a MONEY number is lakh; (3) `-` and `/` inside an ID are a pause, naming them is the +1 alternative; (4) the fallback never names a separator between digits, a RANGE dash reads "to", ½ ¼ ¾ never dropped;
(5) non-score `a/b` prefers "by" / "बटा" over "slash"; (6) a written fraction before a unit prefers its fraction word.
"**Not changed on purpose.** The bench's p3lib scorer misses several correct Tamil forms ... Those are scorer issues, so the grammar was not bent to fit them."
Files changed in tracked code: `normaliser/wfst/{api,codes,fallback,measure,money,prep,ranges}.py`, `tests/test_codes.py`, `tests/test_ranges.py`.

### 11.2 Eval-set cleaning (`eval_set/clean.py`, `eval_set/data/{raw,clean,reviews}`)

Per `eval_set/data/README.md`:

| Set | Rows | What it is |
|---|---|---|
| `raw/` | 1,218 | the Gemma 31B build of 2026-11-04, "Frozen: never edited" (moved from `data/v1/`) |
| `clean/` | 1,206 | "**Current.** `raw` plus the human reviews, the patches and the code rules. Rebuilt, never hand-edited." via `python -m eval_set.clean` |
| `handwritten/` | 50 | hand-written adversarial mid-term rows (25 + 25) with no model in the loop |
| `reviews/` | – | review exports from `review.html` |

`eval_set/clean.py` applies: human reviews, `patches.jsonl` (231 lines, each with a `why`; 5 are drops), deterministic rules (e.g. the clock word after a time belongs to the time span), then re-validates changed rows with `validate.check_gold`.
**First review:** your export `eval_set/data/reviews/member_a_2026-11-04.json` (exported 2026-11-04 16:03 UTC = 21:33 IST) holds 25 reviewed rows: 11 ok, 7 fix, 7 drop.
"What `clean` fixed so far (2026-11-04)": the 7 drops removed; "X से Y", "X se Y", "X முதல் Y" ranges are now one RANGE fact; an audit of the 444 Devanagari and Tamil rows, of which 213 were patched and 5 garbled rows dropped
(Tamil அரை / முக்கால் times, lakh conversions, ID digits, wrong classes, stray Malayalam or Kannada letters).
Open items listed there: unmapped `others` kinds, trimming to 400 + 400, a second review, the name recordings (`ref_wav`).
Files: `eval_set/data/clean/{final.jsonl (1,206 rows), changes.jsonl (285), patches.jsonl, review.csv, stats.md, midterm.*}`, edits to `eval_set/{prompts.py, run.py, review.html, tests/test_eval_set.py, PLAN.md, README.md}`.

### 11.3 Hand-written mid-term rows (`eval_set/handwritten/`, `eval_set/data/handwritten/`)

50 rows (25 hi-en + 25 ta-en), written with no model in the loop, in three passes kept in `rows_pass1.py`, `rows_pass2.py`, `rows_pass3.py` (+ `spec.py`, `build.py`): blind (20), gap-filling against what the Gemma set lacks (15), and attack (15).
Totals: 206 official facts (MONEY 69, DATETIME 67, ID 42, PHONE 21, RANGE 4, EMAIL 3), 48 names, `ref_wav` still null. Every row passes `eval_set.validate.check_gold`.
Report: `docs/reports/midterm_eval_handwritten.md` (untracked), which also lists each row with the number of facts each tier gets wrong.

### 11.4 `experiments/midterm_eval_attack` (logbook entry dated 2026-11-04)

> Wrote the `midterm_eval` slice ... in three passes: blind, then filling what the Gemma set lacks, then while attacking the chunker / WFST grammars / regex renderer. Final run on all 50 (206 facts): chunker 36 wrong type + 21 split;
> WFST 28 top-1 misses (mostly fallback); regex renderer 67 facts not in an accepted form, 23 in a forbidden form.

Second attack, on a worktree of `origin/member_b/eval-v2` (f6ab1bb), with gold 14-tag labels instead of the MuRIL tagger: 33 facts not said in any accepted form, 4 in a forbidden form, 24 of 50 rows fully correct; with no tags 68 / 16.
The README's table of recurring failures (Hindi fraction word before a digit such as `Saade 4 baje`; a decimal next to a unit read as a date; spaced digit groups read as amounts; decimal crore/lakh; apostrophe years; month-first dates; Tamil glued ordinal suffix;
non-₹ currency marks; abbreviations spelled) is the work list for the next round. Per `docs/reports/midterm_eval_handwritten.md` §10, next steps are: replace ~20 format-only rows with discourse-dependent ones, run the MuRIL V2 tagger over the 50 texts on the cluster,
and fix the recurring causes in `normaliser/wfst` (`clock.py`, `money.py` prefix words, `dates.py` apostrophe and month-first, `codes.py` spaced groups) and `tagger/rule_chunker.py`.
Not promoted anywhere yet.

### 11.5 Other uncommitted edits

`AGENTS.md`, `experiments/LOGBOOK.md`, `experiments/README.md`, `shared/paths.py` (new `EVAL_SET_DATA` constants), `docs/reports/midterm_eval_handwritten.md`.

---

## 12. Things that do not line up (found while writing this)

Flagged rather than silently fixed.

1. **Pool size.** `docs/plans/tagging.md`: 30,136 carriers (25,664 / 1,494 / 2,978). `experiments/LOGBOOK.md` (fact inventory) and the rerank report: 109,731 rows. Different times; the repo's text does not reconcile them.
2. **Test counts.** "158 tests pass" (`10f87b8`), "879+ tests" (grammars report), "796 tests green" (`wfst_grammar_iter`), "119" for plain `pytest` in `docs/maintaining.md`. They count different scopes and dates.
3. **`docs/README.md`** still links `LOGBOOK.md` inside `docs/`; the ledger moved to `experiments/LOGBOOK.md` in `f125ffa`. This document's own link below uses the correct path.
4. **Bake-off outcome.** The logbook has the 27 October "in progress" entry but no completion entry for the Encoding A suite.
5. **`Ubuntu` commits.** Treated as the teammate's (see top).
6. `baseline.md` says "seed 5" for the frozen scorer val, while the sample seed is **4**. `docs/plans/scorer.md` has `SEED_VERSION=5` (a version of the seed data), distinct from `SAMPLE_SEED=4`.

---

## 13. The state of things now (2026-11-04)

- **Tag set.** 14 types plus `lang`, in decision order (`docs/tags.md`):
  `RANGE · MONEY · MEASURE · DATETIME · PHONE · EMAIL · ID · ORDINAL · FRACTION · CARDINAL · LETTERS · ABBREVIATION · NAME · PLAIN`; `lang` ∈ `en, hi, ta`. Lineage: `tn/semiotic.py` (26 Oct, 4 languages) → the 14-type remap in `6503459` (31 Oct) → `shared/semiotic.py` (1 Nov).
  The older p3 labels (31) and markup are obsolete as a tagging target; the renderer still reads them until a 14-tag adapter exists.
- **Layout.** `shared/`, `dataset_generation/`, `eval_set/`, `tagger/`, `normaliser/` (with `p3lib/`, `wfst/`), `frontend_pipeline/`, `experiments/`, `docs/`.
- **Normaliser.** 12 fact classes behind `normaliser.wfst.api.normalise`; grammar-proper 91.1% on 11,265 held-out real spans, 0 leaks; on eval v2 the iterated grammars tie the p3 renderer path (−0.4, CI −1.2..+0.5).
- **Eval set.** 1,218 raw → 1,206 clean rows; 50 hand-written rows; 25 rows human-reviewed.
- **Open work**, as recorded: native-speaker review of Tamil/Hindi readings; export the remaining grammars as FARs and cut latency (MONEY/RANGE over the 10 ms budget); trim the eval set to 400 + 400 and run a second review; record name audio with consent;
  run the tagger on the hand-written rows; merge `member_b/tagger-train` (prompt v3e, `gemma_v1`) which "is **not merged** into `main` or `member_a/tagger-wfst`" (`docs/dataset_generation.md`); build the 14-tag → renderer adapter in `frontend_pipeline/`.

## 14. Where everything is

| Topic | File |
|---|---|
| The picture, and the rules for adding code | [architecture.md](../../reports/architecture.md), [maintaining.md](../../reports/maintaining.md) |
| Tag set and `lang` rules | [tags.md](../../reports/tags.md) |
| Per component | [shared.md](../../reports/shared.md), [dataset_generation.md](../../reports/dataset_generation.md), [tagger.md](../../reports/tagger.md), [normaliser.md](../../reports/normaliser.md), [frontend_pipeline.md](../../reports/frontend_pipeline.md) |
| WFST design record | [wfst_grammars.md](../../reports/wfst_grammars.md), plan [plans/grammar_build_plan.md](../../reports/plans/grammar_build_plan.md), [plans/wfst_bert_rerank.md](../../reports/plans/wfst_bert_rerank.md) |
| Scorer decisions and baselines | [plans/scorer.md](../../reports/plans/scorer.md), [reference/baseline.md](../../reports/reference/baseline.md) |
| Tagging research plan | [plans/tagging.md](../../reports/plans/tagging.md), [research/harvest_plan.md](../../reports/research/harvest_plan.md), [research/code-mixed-text-sources.md](../../reports/research/code-mixed-text-sources.md) |
| Experiment ledger (every run, newest first) | [../experiments/LOGBOOK.md](../../experiments/LOGBOOK.md), [../experiments/README.md](../../experiments/README.md) |
| Reports | [reports/wfst_bert_rerank_report.pdf](../../reports/reports/wfst_bert_rerank_report.pdf), [reports/wfst_grammars_real_data.pdf](../../reports/reports/wfst_grammars_real_data.pdf), [reports/tn_testset_research.md](../../reports/reports/tn_testset_research.md), [reports/midterm_eval_handwritten.md](../../reports/reports/midterm_eval_handwritten.md) |
| GPU cluster | [cluster.md](../../reports/cluster.md) |
| Eval set | [../eval_set/PLAN.md](../../eval_set/PLAN.md), [../eval_set/README.md](../../eval_set/README.md), [../eval_set/data/README.md](../../eval_set/data/README.md) |
| Problem statement and references | [reference/ps.md](../../reports/reference/ps.md), [reference/Evaluation.md](../../reports/reference/Evaluation.md), [research/](../../reports/research) |
| Experiments' own READMEs | [../experiments/fact_inventory/README.md](../../experiments/fact_inventory/README.md), [grammar_spike_money](../../experiments/grammar_spike_money/README.md), [wfst_grammar_run](../../experiments/wfst_grammar_run/README.md), [wfst_grammar_iter](../../experiments/wfst_grammar_iter/README.md), [wfst_vs_bert_rerank](../../experiments/wfst_vs_bert_rerank/README.md), [midterm_eval_attack](../../experiments/midterm_eval_attack/README.md) |
