# Pronunciation scorer: roadmap to the final submission

> **Historical document**, written during the work and kept as it was. Folder names such as `pronunciation_phase2_dump/` refer to `experiments/pronunciation/<folder>/` in this repo; `TTSCOMP/` is the repo root. The story in one place: [README.md](README.md).


Written 2026-11-27. **This is the single plan for the pronunciation scorer.** It merges the original gap list (formerly `docs/submittable_save.md`) with the executable roadmap. Progress is tracked in `decision_log_28nov.md`, and the background reasoning is in `beat_indicconformer_plan.md`.

**Total: about 3 working days.** Most model runs go overnight, unattended. Times come from today's measured speeds on the laptop CPU:

| Step | Speed |
|---|---|
| xnpx forward | ~0.3 s per clip |
| IndicConformer forward | ~0.6 s per clip |
| MMS-1b-all forward | ~3.5 s per clip |
| MMS-TTS synthesis | ~1 s per clip |
| Re-scoring stored outputs (CTC only) | seconds |

---

## 0. What the PS needs from the pronunciation scorer (the finish line)

| Deliverable | What pronunciation must put in it | Done? |
|---|---|---|
| Working system | `python tts_evaluator.py ...` gives a numeric `pronunciation` row for every clip and a valid `predicted_word` on every minimal-pair row | ✅ (current scorer) |
| Baseline | the declared IndicConformer CTC GOP, same fields, frozen | ✅ |
| Controlled comparison (Rigour) | the same evaluator with our contribution removed, on the same held-out audio | ⬜ phase 3 / 5 |
| Errors by category, CIs, limits (Rigour) | results per contrast type, 95% CIs, honest limits | ⬜ phase 3 |
| Explained scores (optional, novelty) | flagged word or sound, *measured* against known errors | ⬜ phase 6 |
| `freeze.txt` | commit, SHA-256 of every checkpoint file (system + baselines), command, seed | ⬜ phase 8 |
| `code.zip` | `pronunciation/`, `baselines/`, `scoring/`, the experiments, a README with one command per headline result, pinned requirements | ⬜ phase 9 |
| `outputs.zip` | Part 4 score CSVs (system + baselines) on the released evaluation items | after the inputs release |
| `evaluation.zip` | every measurement behind the report, scored with `scoring/part4_score.py` | ⬜ phase 9 |
| `data_manifest.csv` | FLEURS, Kathbath, our recordings, TTS models; licence; hours | ⬜ phase 9 |
| `report.pdf` / `summary.md` | the pronunciation section and one plain-language example | ⬜ phase 9 |

### How pronunciation is scored (from the PS)

| Measure | Points | Pronunciation's share | What decides it |
|---|---|---|---|
| Agreement with listeners | 3 | 2 of 6 criterion–language cells, about **1.0 pt** | Spearman with the listeners' mean 1–5 rating ÷ the listener-vs-listener correlation |
| Word identification | 1 | **all of it** | exact match of `predicted_word` with the agreed `heard_word` (`unclear` is a label of its own) |
| Pairwise ranking | 1 | none | naturalness and speaker similarity only |

- **A missing output zeroes all of Part 4.**
- **Baselines don't change points:** every measure is absolute.
- **Rigour (10 pts):** controlled comparisons, ablations, errors by category, CIs, limits.
- **Reproducibility (10 pts):** the judges re-run the frozen code and must match within 2%.
- **Part 3 is our lead part,** so Part 4 counts under "novelty and depth: rest of the system".

### Status of the original gap list

| # | Gap (from the first analysis) | Status | Where |
|---|---|---|---|
| 1 | No submittable tool | ✅ done | `TTSCOMP/pronunciation/`, regression-checked |
| 2 | NaN scores possible (missing output) | ✅ done | neutral fallback; stress test passed |
| 3 | Declared IndicConformer baseline never run | ✅ done | `TTSCOMP/baselines/pron_indicconformer_gop.py`; first numbers in `pronunciation_baseline_unseen/` |
| – | MMS round-trip baseline wrote column names | ✅ fixed | `TTSCOMP/baselines/pron_mms_roundtrip.py`, regression 213/213 |
| 4 | No PS scoring code | ✅ done | `TTSCOMP/scoring/`, matches the PS worked example |
| 5 | Nothing frozen | ⬜ | phase 8 |
| 6 | No agreement evidence with 1–5 ratings | ⬜ | optional dev listener ratings (end of doc) |
| 7 | Tamil word ID never tested on real speech; ra/ṟa and ṉa/ṇa failure | ⬜ | phase 1 (T4 + T5) and phase 3 |
| 8 | Hindi phoneme decision still conditional | ⬜ superseded | the ear is now chosen in phase 3a |
| 9 | Scattered controlled comparisons | ⬜ | phase 3d |
| 10 | Word logic fragile on other teams' sets | ✅ done | `pronunciation/words.py` + stress test |
| 11 | Environment not unified | ✅ done | `pronunciation/requirements.txt`, fresh install works |
| 12 | Hard-coded `/Users/...` paths | ⬜ | phase 9 |
| 13 | Pareto frontier missing | ⬜ | phase 3e |
| 14 | `data_manifest.csv` rows missing | ⬜ | phase 9 |
| 15 | Explained scores (optional) | ⬜ measure | phase 6 |
| 16 | τ = 0 for `unclear`, write down the reason | ⬜ | phase 9 (report text) |
| – | Placeholder in `tts_evaluator.py`, evaluator crash on one WAV | ✅ done | full 900-row run passed |

---

## Phase 0: Finish today's test (running, done about 19:05)

Mispronounced audio with a fixed correct text (`pronunciation_audio_errors/`). It decides whether IndicConformer's lead is real hearing or a text prior. **No action, just read the result.**

---

## Phase 1: Build the dev and test data once (1.5 h of work, plus 2 h unattended)

We need *dev* sets to choose things on and separate *test* sets to report on. Anything chosen on a test set is not evidence.

| Set | Use | How | Time |
|---|---|---|---|
| D1 FLEURS **validation** hi/ta, errors written into the text | dev | download 2 parquets, same `prepare.py` as `pronunciation_baseline_unseen` | 15 min |
| D2 mispronounced audio from FLEURS **validation** (MMS-TTS) | dev, and **training data for the learned layer** | `pronunciation_audio_errors/synth.py` on validation sentences, 150 per language × 3 | 15 min |
| T1 FLEURS **test** + our speakers, errors in the text | test | done (`pronunciation_baseline_unseen`) | – |
| T2 mispronounced audio, FLEURS **test** (MMS-TTS) | test | done (today) | – |
| T3 mispronounced audio, FLEURS **test**, **Indic Parler-TTS** | test on a TTS family nothing was tuned on | same script with Parler (cached locally) | ~2 h unattended |
| T4 synthetic **word ID**: sentences whose word has a real-word PS partner, spoken both ways by MMS-TTS and Parler | test for `predicted_word` | pick words with a real-word partner (Hindi list `hi_50k.txt`; Tamil list from FLEURS train text), 100 pairs per language; include ra/ṟa and ṉa/ṇa | 30 min of work + 40 min unattended |
| T5 **real-speech Tamil word ID** (gap 7) | Tamil `predicted_word` on real voices | The same build as `pronunciation_wordid_kathbath` on Kathbath Tamil. Valid for our ears; IndicConformer trained on Kathbath, so its number there is marked leaked. Optionally, a team member records ~20 native Tamil minimal pairs: separates "TTS merges the sounds" from "the scorer can't hear them". | 30 min of work + 40 min unattended (+ recording time) |

Coding time: **~2 h**. Unattended: **~3 h**, run in the evening.

---

## Phase 2: Score everything once and store every sound (1 h of work + ~3.5 h overnight)

**Key trick:** score each clip with each ear **once**, and save the per-sound GOP for every checked sound, not only the clip score. Every later study (percentages, prior removal, the learned layer, explanations) then becomes seconds of re-analysis instead of a re-run.

- **Code (1 h):**
  - add `aggregate="raw"` to the engines, so they return the per-sound records: position, word, contrast type, GOP, rival, aligned start and end;
  - one `dump_positions.py` that writes them to parquet.
- **Ears:**
  - Hindi: xnpx (ours), IndicConformer, Vakyansh-hi.
  - Tamil: MMS letters (ours), IndicConformer, Vakyansh-ta.
- **Cost:** about 2,100 clips per language over all sets.
  - Hindi ≈ 2,100 × 1.4 s ≈ 50 min.
  - Tamil ≈ 2,100 × 4.6 s ≈ 2.7 h (MMS dominates).

  Two processes in parallel finish in **~3.5 h overnight**.

---

## Phase 3: The studies (2 h, all on stored outputs)

**3a. Which ear?** One-error AUC on D1 and D2 (dev), then reported on T1–T3 (test), per language. Decision rule, fixed in advance:
- Pick the ear with the best **D2** (mispronounced audio) one-error AUC.
- Overrule it only if it loses T4 word ID with a CI that excludes 0.

**3b. Which percentage? This answers "why 10%".**
- **Sweep:**
  - the single worst sound;
  - worst 5%, 10%, 15%, 20%, 30% and 50%;
  - the plain mean;
  - each with a minimum of 1, 3 or 5 sounds.
- **For each ear:** choose on dev (D1 + D2), report on test (T1–T3) with 95% CIs.
- **Output:** a curve of AUC against fraction for the report (one figure).
- **If 10% isn't best on dev,** we switch to whatever is. The point is that the choice is made on data the result isn't reported on.

**3c. Errors by category.** Every result split by contrast type (aspiration, place, length, nasal, gemination) and by language. The PS wants "errors divided by category".

**3d. Controlled comparison.** Same ear, same audio:
- full recipe;
- minus worst-10% (plain mean);
- minus the PS-contrast rivals, i.e. a plain GOP with all-letter rivals (this one needs a CTC re-run, ~20 min);
- minus the robust word matching (old prefix swap).

**3e. Pareto frontier (gap 13; the PS asks for it for every model).** One plot per language of one-error AUC against parameter count, and against seconds per 10 s clip. Points:
- xnpx (300M);
- MMS-1b-all (1B);
- IndicConformer (600M);
- Vakyansh;
- ZIPA and speech31 (earlier runs);
- the team Tamil model.

All the numbers exist after phase 2 plus today's runs, so this is about 20 min.

Time: **~2.5 h** including writing the results down.

---

## Phase 4: Remove the subword text prior (2 h of work + 30 min run). Only if IndicConformer wins phase 3a.

Two training-free variants, scored on the stored log-probabilities:
1. **Character-level pieces:** the intended text and every rival are split into single-character pieces, so no candidate gets a "spelling bonus".
2. **Free-decoding normalisation:** GOP relative to the ear's own unconstrained best path (classic GOP).

Keep a variant only if it improves D2 (dev) without hurting D1.

---

## Phase 5: The learned part (3 h of work + 30 min run). The main novelty.

**What:** a small logistic-regression layer per language. It decides whether each checked sound was said correctly. It is not a deep network: easy to train, explain and freeze.

**Labels for free:** in D2, the TTS was told to say a known wrong sound at a known position. So every checked sound has a label: 1 = the spoken error, 0 = everything else. That gives about 150 sentences × 2 erroneous versions × ~50 sounds per language, roughly 15,000 labelled sounds, at no cost.

**Features per sound (from phase 2's dump):**
- GOP from each good ear, e.g. IndicConformer **and** our ear: fusion;
- contrast type (one-hot);
- vowel vs consonant;
- position in the word (first, middle, last);
- aligned duration of the sound, relative to the clip's average;
- number of rivals;
- the margin between the best and second-best rival.

**Outputs:**
- **Clip score:** worst-10% (or the fraction chosen in 3b) of the predicted probability "said correctly".
- **Word ID:** a second tiny logistic regression on [margin from each ear, contrast type], trained on D2-style minimal pairs from **validation** sentences only.

**Honest testing:**
- Trained only on D2 (MMS-TTS, validation sentences).
- Tested on T2 (same TTS, new sentences) and T3 (Parler, never seen).
- False alarms tested on T1 human speech.
- Word ID tested on T4.

**Ship rule (fixed now):** ship it only if it beats the best single ear on **both** T3 and T1, with CIs.

**Controlled comparisons for the report:**
- the layer vs the best single ear;
- each ear removed;
- each feature group removed.

**How easy is this?**
- Easy: scikit-learn-free logistic regression in numpy (as in TTSCOMP's shortcut check).
- The weights are a few dozen numbers, saved as JSON and hashed in `freeze.txt`.
- Training takes seconds.
- The real cost is phase 1–2 data, which we need anyway.

---

## Phase 6: Explainability, measured (1.5 h, on stored outputs)

We already output the 3 most doubtful sounds per clip: word, intended sound, the rival it was closer to, contrast type, time. Now we can **measure** it, because in T2/T3 we know where the error is.

| Measure | Definition | Compare with |
|---|---|---|
| Hit@1 | the top flag is in the mispronounced word | chance = 1 / number of words in the clip |
| Hit@3 | the error word is among the 3 flags | chance = 3 / words |
| Right contrast | the flag names the right contrast type | chance = 1 / types present |
| Time accuracy | the flagged time span overlaps the aligned error word | – |
| False alarms | flags on correct audio (T1 human, k0 audio) | lower is better |

Also: 3 worked examples for the report and `summary.md`, e.g. "in फलों, फ was closer to प, 2.1–2.4 s".

The output CSV contract is fixed, so explanations go in the `--explanations` file, which belongs in `evaluation.zip`.

---

## Phase 7: Put the winner into the package (2.5 h)

- **Ear:** if IndicConformer wins, add an `IndicConformerEngine` to `pronunciation/models.py`, ported from `baselines/`, same recipe.
- **Learned layer:** if it ships, add `pronunciation/head_{hi,ta}.json` and apply it in `score_row`.
- **Re-run every check:**
  - unit and contract tests (seconds);
  - stress test (2 min);
  - evaluator end to end on PART_FOUR_DATASET (~15 min);
  - a fresh regression baseline.
- **Update** `README.md` and `requirements.txt`.

---

## Phase 8: Freeze (1 h + 30 min unattended)

- **`freeze.txt` lines:**
  - the commit;
  - SHA-256 of every checkpoint file: ears, adapters, tokenizers, head JSON, and the baselines' checkpoints;
  - exact commands;
  - seed.
- **Determinism:** run the frozen scorer twice on PART_FOUR_DATASET and confirm the outputs are byte-identical, ~30 min unattended.
- **Clean-machine check:** a fresh venv from `requirements.txt` gives the same scores. This is the "Runs as documented" anchor for Reproducibility.

---

## Phase 9: Package and write (3 h)

- **`code.zip` README:** one command per headline result, e.g. "unseen-audio AUC table", "percentage sweep", "learned layer vs single ear".
- **`evaluation.zip`:** all `results/summary.txt` files, plus `part4_score.py` outputs for the system and both baselines.
- **`data_manifest.csv` rows:**
  - FLEURS (CC-BY-4.0, hours);
  - Kathbath (CC-BY-4.0, used for dev only, and IndicConformer trained on it);
  - our recordings;
  - MMS-TTS and Parler outputs used as synthetic data.
- **Report section, roughly half a page:**
  - method;
  - the 3 baselines;
  - the text-error vs audio-error finding;
  - the percentage curve;
  - the controlled comparison;
  - categories;
  - limits.
- **`summary.md`:** one sentence on the problem and one worked example of an explained score.
- **Repo hygiene (TTSCOMP, before any push):**
  - remove the hard-coded `/Users/...` Kathbath paths in `pronunciation_wordid_kathbath/` (gap 12);
  - add the missing experiment folders, code and reports only: `pronunciation_unclear_tau`, `pronunciation_phoneme_tamil_v2`, `pronunciation_baseline_indicconformer`, `pronunciation_baseline_unseen`, `pronunciation_audio_errors`;
  - add `Pronunciation Scorer Formulation.md` and an index `PRONUNCIATION_EXPERIMENTS.md` (final / ablation / superseded);
  - anonymise `tamil_phoneme_recogniser_p/` (cluster username and paths);
  - drop the 1.26 GB weights from unpushed commit `9243d7e` and put them behind a link;
  - keep `.venv/`, `data/` and audio out;
  - the repo stays private until results are announced.
- **Report text for τ = 0 (gap 16):** `unclear` is never output, because the PS scores it by exact match and on clear speech it is always wrong. τ can only be fitted on listener labels.

---

## Phase 10: After the organisers release the answers (same day)

1. Run `scoring/part4_score.py` with the published seed on all pooled sets, for the system, both baselines and the main ablations. The paired differences come from the same bootstrap draws.
2. Put the results in `evaluation.zip` and the report.
3. If listeners used `unclear`, report how often, and what a τ fitted *after the fact* would have given. Label it as post-hoc, not used.

---

## Optional, after the core is frozen

| Item | Work | Run | Notes |
|---|---|---|---|
| **Delivery: pace** | 2 h | 15 min | Rate = sounds per second of speech from our CTC alignment. Validate with MMS-TTS at known speeds (Spearman) and on human speech. |
| **Delivery: question by pitch** | 3 h | 20 min | Final-rise score from a pYIN pitch contour. Validate on statement and question pairs. |
| **Dev listener ratings** | 2–3 h *per listener* (people's time) | – | 2 natives per language rate 1–5 pronunciation and the heard word on PART_FOUR_DATASET. This gives a Spearman estimate and real word-ID labels before the freeze. Recommended if anyone is available. |

---

## Schedule (as fast as possible)

| When | What | Your time | Machine time |
|---|---|---|---|
| **Today, evening** | Phase 0 result. Phase 1 data built; Parler and dev synthesis left running. | 15 min to read | 2.5 h overnight |
| **Day 1, morning** | Phase 2 dump code, then start the dump (runs ~3.5 h) | – | 3.5 h |
| **Day 1, afternoon** | Phase 3 studies (ear, percentage, categories, controlled comparison). Phase 6 explainability. | 30 min review | – |
| **Day 2, morning** | Phase 4 prior removal (if needed). Phase 5 learned layer. | 30 min review | 1 h |
| **Day 2, afternoon** | Phase 7 integrate the winner, all checks | – | 30 min |
| **Day 3, morning** | Phase 8 freeze and determinism | – | 30 min |
| **Day 3, afternoon** | Phase 9 packaging and report section | 1 h to edit the text | – |

**Risks and fallbacks:**
- **Parler synthesis is slow on CPU:** run it on MPS, or synthesise 100 sentences instead of 150.
- **The learned layer fails its ship rule:** ship the best ear plus the chosen percentage. The negative result still goes in the report.
- **Vakyansh models don't load or are poor:** drop them and note it as checked.
- **Total machine time exceeds a night:** the shared GPU cluster is only worth it for synthesis at scale, and it needs your go-ahead.
