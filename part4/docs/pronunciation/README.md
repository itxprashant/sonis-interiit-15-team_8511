# Part 4 pronunciation: the whole story

> **Submitted system (this branch):** Hindi = Option C, as described here. Tamil = **P6** by default (`pronunciation/p6_tamil.py`: MMS Tamil + CDAC w2v-BERT + IndicConformer CTC, scaled, worst 3%); the Tamil analysis in this doc is Option C (MMS-1b letters, worst sound), available as `--tamil_method optionc`. P6 was chosen on Kathbath text-error tests and has not been run on spoken errors (see `docs/PART4_FINAL_METHODS.md` §5). The story below ends at the 28 Nov freeze of Option C; P6's selection is in `pronunciation/appendixA/`.

This is the single entry point for the pronunciation work in Part 4 (Track 1, Hindi and Tamil). It covers what we built, every experiment in order (failures included), the final choice, the results, the limits, and where every file is.

## 1. The task and how it is scored

The evaluator reads a manifest (`clip_id, audio_path, language, text, reference_audio_path, target_word, contrast`). For every clip it writes a pronunciation `score`. For minimal-pair clips it also writes `predicted_word`: the target word, the contrast word, or `unclear`.

| Measure (from the PS) | Points | What decides it |
|---|---|---|
| Agreement with listeners | 3 in total, of which about 1 for pronunciation (2 of 6 criterion–language cells) | Spearman between our score and the listeners' mean 1–5 rating, ÷ the listener-vs-listener correlation, **per language** |
| Word identification | 1 | Exact match of `predicted_word` with the word listeners agreed they heard (`unclear` is a label of its own) |

A missing output zeroes all of Part 4. Baselines are reported but don't change the points.

## 2. The frozen system

| | Hindi | Tamil |
|---|---|---|
| Acoustic model | `ai4bharat/indic-conformer-600m-multilingual` @ 2a77d305 (CTC, its own BPE pieces) | `facebook/mms-1b-all` @ 3d33597e, `tam` adapter (CTC, letters) |

- **Per sound:** for every sound with a PS contrast partner (aspiration, retroflex vs dental, vowel length, nasalisation, gemination), GOP = log P(text | audio) − max log P(text with that one sound swapped | audio).
- **Clip score:** sigmoid(GOP) of the single worst sound ("option C", frozen 28 Nov 2026).
- **`predicted_word`:** whichever of the target and contrast sentences fits the audio better. Never `unclear` (τ = 0).
- **Explanations:** up to 3 doubtful sounds per clip, each with its word, the sound it resembled and its time.

There is no language model, no training and no API, and the system runs on CPU. Code: `pronunciation/`. Exact checkpoints, hashes and commands: `pronunciation/freeze.txt`. How to run it: `pronunciation/README.md`.

## 3. The story in order

| Date (2026) | Question | What we did | Result | Decision |
|---|---|---|---|---|
| 30 Oct | What does the midterm baseline do? | Re-ran the MMS-1b ASR round trip (1 − CER; word found in the transcript) | Reproduced exactly; **24.6% of minimal-pair clips come out `unclear`** | It needs a real pronunciation method |
| 30 Oct | Can forced-CTC GOP over the PS contrasts work? | Version B: MMS-1b letters. Version A: espeak IPA + wav2vec2 phonemes | **B: word ID 0.91 Hindi / 0.79 Tamil vs the baseline's 0.59 / 0.50** on synthetic pairs. A fails: its decisions follow the text, not the audio | Build on letter GOP. The script is phonemic for these contrasts |
| 31 Oct | How good is it on real native speech? | 300 Kathbath clips per language; errors written into the text | Correct speech scores 0.94 / 0.95; one-error AUC **0.66 / 0.65 vs the baseline's 0.61 / 0.57**; false alarms 3–4% | This became the clip-score baseline to beat |
| 31 Oct | Better clip scores without training? | Worst 10%, edge trimming, per-contrast calibration, duration | **Worst 10%: 0.680 / 0.660.** Calibration −0.13 (failed); duration: no effect | Adopt worst 10% |
| 31 Oct | Does naturalness scoring notice missing words? (side question) | English, UTMOS: 2 words removed vs intact | No: −0.012 MOS | Naturalness can't stand in for completeness |
| 2–3 Nov | Do language-specific *phoneme* models beat letters? | Hindi: `xnpx` IPA model with reverse-engineered text-to-phoneme rules | **Hindi phonemes 0.738 vs letters 0.680** on Kathbath; real-speech word ID 0.895 vs 0.876 | Hindi switches to phonemes |
| 2 Nov | Tamil phoneme model? | `speech31` XLS-R Tamil phonemes | 0.630 vs letters 0.660, and no licence | Tamil stays on letters |
| 3 Nov | Is ZIPA (universal phone model) better? | ZIPA-CR large | Hindi 0.617 (vs 0.738), Tamil 0.630 (vs 0.660) | Rejected |
| 11 Nov | Should we ever say `unclear`? | Margins from real-speech word ID | `unclear` is an exact-match label in the PS, so on clear speech it's always wrong | τ = 0; the margin is kept as a confidence |
| 12 Nov | Our Part 4 test set | 30 texts × 5 systems (Sarvam Bulbul v3, Indic Parler-TTS, MMS-TTS, OmniVoice clone, human) × 2 languages, one shared speaker reference per language | 300 clips, 115 minimal-pair clips | `PART_FOUR_DATASET/` |
| 14 Nov | A team-trained Tamil phoneme model? | XLSR-53 on Kathbath, espeak labels; external test on FLEURS | 0.640 vs letters 0.656. The espeak labels hide 15–20% of length/place errors | Tamil stays on letters |
| 27 Nov | Against the declared baseline (IndicConformer GOP, mean)? | Unseen FLEURS + our speakers; then **MMS-TTS speaking the errors** with the text kept correct | IndicConformer wins clearly when the error is in the text, but **ties when the error is spoken** (0.581 vs 0.550 Hindi, 0.542 vs 0.565 Tamil) | Text-error tests flatter ASR-trained models (a **text prior**), so choose on spoken errors |
| 27–28 Nov | Which model, which aggregation, properly? | Dev/test sets D1–T5; every model scores every set once and every sound is stored; rules written before any number was seen ([roadmap](roadmap.md)) | Rule picks IndicConformer (Hindi D2 +0.024, Tamil +0.001, both noise). **Single worst sound wins dev for every model.** Post-hoc: Tamil MMS beats IndicConformer on spoken errors (+0.070 [+0.017, +0.119]) | **Option C:** IndicConformer for Hindi, MMS-1b for Tamil, single worst sound |
| 28 Nov | Are the explanations useful? | Hit@1: is the top flag in the mispronounced word? | **3–5× chance** on spoken errors (0.27 Hindi, 0.35 Tamil vs 0.06 / 0.09); right contrast 77–95% when the word is right; many clean clips get a flag | Claim "above chance", not "reliable" |
| 28 Nov | Freeze and validate | Package checks; IndicConformer engine identical to the baseline; old settings reproduce stored outputs; full rebuild of every set and study | Everything reproduces exactly; T2 end to end: **0.589 Hindi / 0.619 Tamil** | Frozen and pushed (`pronunciation/freeze.txt`) |
| 28 Nov | Final vs baseline, compute | Re-analysis of stored scores; Pareto frontier | Tamil +0.077 [+0.023, +0.124] on spoken errors, Hindi a tie; 0 GPU-hours; both final models top their frontier | Report §5.5 |
| 28 Nov | PS optional direction "Delivery" | Model-free pace and question-by-pitch tool, validated on known-truth audio | Pace accurate and unaffected by silence (naive measure −15%); question detection moderate (AUC 0.74 / 0.87 for a +6 semitone rise) | `delivery/`; see [delivery_explained.md](delivery_explained.md) |
| 29 Nov | Do the scores make sense by ear? | 5-clip listening test; per-sound breakdown | A clean human clip scores 0.96. **A good Tamil human clip scores 0.000 from one borderline sandhi sound** | See [p_score_ex.md](p_score_ex.md) |
| 29 Nov | Does the clip score order humans above TTS? | Same-text human vs TTS on our Part 4 set | Single worst sound **48% / 52% (chance)**; worst 10% 55% / 63% | **Keep the frozen recipe**; state it as a limitation ([p_score_ex.md §8](p_score_ex.md)) |
| 29 Nov | Why is Hindi word ID weak on TTS audio (0.595)? | Split by what the TTS said; does the margin move? | 0.98 when the TTS says the sentence's word, **0.21 when it says the partner**. The margin moves toward the partner in 82% of items, but the whole-sentence prior keeps it above 0 | Known weak spot. A word-only decision is the candidate fix, not applied before the freeze |

## 4. What did not work, and why (negative results)

| Tried | Why it failed |
|---|---|
| espeak IPA + wav2vec2 phonemes (both languages) | Decisions followed the text, not the audio |
| Per-contrast percentile calibration | Spread correct sounds over 0–1 and added noise (−0.13 AUC) |
| Tamil phoneme models (`speech31`; ZIPA; our own espeak-trained model) | Phoneme labels (Epitran / espeak) hide the very length and place contrasts we test; letters keep them |
| Choosing a model on text-error tests | Models trained for ASR use the text as a prior. Their lead mostly disappears when the error is spoken |
| Worst 10% as the final recipe | Clearly behind the single worst sound on inserted-error detection (dev rule). It does order humans above TTS more often, which is the open trade-off |

## 5. Results at a glance (95% CIs in the evidence)

From `experiments/pronunciation/pronunciation_phase9_four_way/` (stored per-sound scores for the GOP methods; the MMS round trip is scored with the baseline's own code):

| One-error AUC / accuracy | Frozen (option C) | Earlier system (xnpx / MMS, worst 10%) | IndicConformer baseline (mean) | MMS round-trip baseline (midterm) |
|---|---|---|---|---|
| Hindi, spoken error (D2, dev) | **0.609** | 0.571 | 0.594 | 0.552 |
| Hindi, text error (T1 FLEURS) | **0.954** | 0.669 | 0.800 | 0.589 |
| Hindi, spoken error (T2, the Part 4 case) | **0.589** | 0.550 | 0.581 | 0.532 |
| Hindi word ID, TTS pairs (T4) | 0.595 | **0.620** | 0.595 | 0.420 (41% `unclear`) |
| Hindi word ID, real speech (Kathbath) | 0.940 (leaked) | 0.895 | 0.940 (leaked) | n/a |
| Hindi, human above TTS (our Part 4 set) | 0.483 | 0.450 | **0.558** | 0.425 |
| Tamil, spoken error (D2, dev) | **0.708** | 0.625 | 0.626 | 0.566 |
| Tamil, text error (T1 FLEURS) | **0.863** | 0.656 | 0.834 | 0.564 |
| Tamil, spoken error (T2, the Part 4 case) | **0.619** | 0.565 | 0.542 | 0.552 |
| Tamil word ID, TTS pairs (T4) | **0.870** | **0.870** | 0.860 | 0.660 (26% `unclear`) |
| Tamil word ID, real speech (Kathbath) | 0.865 | 0.865 | 0.900 (leaked) | n/a |
| Tamil, human above TTS (our Part 4 set) | 0.525 | **0.633** | 0.558 | 0.492 |

"Leaked" means IndicConformer was trained on Kathbath. Notes:
- **The midterm round-trip baseline is the weakest or tied-weakest on every measure.** A large share of its word-ID answers are `unclear`, which the PS scores as wrong.
- **The frozen system leads on error detection in both languages.**
- **The open trade-off:** worst 10% orders humans above TTS more often (see §6).

## 6. Limits and open items

- **Agreement with listeners is unproven.** No listener ratings existed before the freeze. The proxy (human above TTS) is at chance for the frozen recipe. See [p_score_ex.md §8](p_score_ex.md).
- **Hindi word ID on TTS audio** is the weak spot: 0.595 on synthetic pairs, with nasals near chance. The scorer hears the difference but the sentence prior wins.
- **Same-family test audio:** the spoken-error test audio is MMS-TTS, the same family as the Tamil model. The non-MMS check (Indic Parler-TTS) was not completed.
- **Explanations** flag many clean clips. The −2 threshold is not tuned per model.
- **τ = 0:** the scorer never says `unclear`. That's right on clear speech; it can only be tuned on the organisers' listener labels.

## 7. Where everything is

| What | Where |
|---|---|
| The scorer, freeze record, tests, validation | `pronunciation/` (`README.md`, `SUMMARY.md`, `freeze.txt`, `validation/`) |
| Declared baselines | `baselines/` (IndicConformer GOP, MMS round trip) |
| PS scoring code (Appendix A bootstrap) | `scoring/` |
| Every research script, set manifest, full rebuild | `experiments/pronunciation/` (`README.md`, `setup.sh`, `run_all.sh`) |
| Delivery tool and its validation | `delivery/`, `experiments/delivery/` |
| Technical report sections | `PART4_TECHNICAL_REPORT.md` §5.1–5.6 |
| The plan (phases 0–10) | [roadmap.md](roadmap.md), plus the earlier [beat_indicconformer_plan.md](beat_indicconformer_plan.md) |
| Decision log and full history to 28 Nov | [decision_log_28nov.md](decision_log_28nov.md), [overnight_results_28nov.md](overnight_results_28nov.md), [history_to_28nov.md](history_to_28nov.md) |
| How the score is calculated; the rating limitation | [p_score_ex.md](p_score_ex.md) |
| Why the score should track listeners, and the "grey zone" (canonical vs natural pronunciation) | [pronunciation_justified.md](pronunciation_justified.md) |
| Delivery explained | [delivery_explained.md](delivery_explained.md) |
| Results and evidence (stored per-sound scores, studies, figures) | Not in git: they go in `evaluation.zip`. `pronunciation_evidence.zip` (README inside maps each claim to its file) |

**To reproduce:** `sh experiments/pronunciation/setup.sh && sh experiments/pronunciation/run_all.sh` (CPU, about 6 h). Headline check: `sh experiments/pronunciation/pronunciation_phase7_validate/run_b4.sh` gives T2 0.589 / 0.619.
