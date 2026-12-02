# Pronunciation submission log

> **Historical document**, written during the work and kept as it was. Folder names such as `pronunciation_phase2_dump/` refer to `experiments/pronunciation/<folder>/` in this repo; `TTSCOMP/` is the repo root. The story in one place: [README.md](README.md).


Plan: `roadmap.md` (the single plan). Code: `TTSCOMP/pronunciation/` (A), `TTSCOMP/scoring/` (C) and `TTSCOMP/baselines/` (B).

## Now
- **Phase 2 dump: ALL DONE 05:25, Nov 28.** Folder `pronunciation_phase2_dump/`. One heavy process at a time. Checked at 03:50. The Mac was asleep on battery from about 01:00 to 03:27 (no data lost, about 2.5 h lost); it is now on AC power:
  1. IndicConformer Tamil: DONE 21:13
  2. Vakyansh Tamil: DONE 21:32
  3. IndicConformer Hindi: DONE 00:16
  4. Vakyansh Hindi: DONE 00:38
  5. xnpx Hindi, our ear: DONE 03:36
  6. MMS Tamil, our ear: DONE 05:25

  `done.flag` appears when everything is finished. Logs: `log_hindi.log`, `log_tamil.log`, `log_xnpx.log`, `log_mms.log`.
- **Phase 3 studies started 03:45 on the stored outputs (`pronunciation_phase3_studies/`, `studies.py` -> `results/summary.txt`).** Rules were written into the script before any number was seen. **Hindi is final; Tamil waits for MMS (about 07:45), then I re-run the script (about 3 min).**
  - **Reproduction check passes.** The dump re-creates the earlier numbers exactly (T2 0.550 / 0.581, T1 0.669 / 0.800, Tamil IC 0.542 / 0.834), so the stored data is right.
  - **3a ear, Hindi.** By the fixed rule (best D2), the pick is **IndicConformer** (D2 0.594 vs xnpx 0.571). **But its lead is within noise:** +0.024 [-0.023, +0.070]. It is not overruled, because its T4 word ID is lower (0.595 vs 0.620) but that CI includes 0: -0.025 [-0.060, +0.010]. Vakyansh is clearly worst everywhere.
  - **3b percentage: big finding.** On dev, the **single worst sound** beats worst-10% for xnpx and IC, Hindi and Tamil-IC:
    - xnpx: D1 0.919 vs 0.694.
    - On test: T1 FLEURS +0.215 [+0.194, +0.236], our own human speakers +0.209 [+0.110, +0.273]. These are text errors.
    - Spoken errors (T2) are unchanged: +0.002 [-0.039, +0.043].
    - So "10%" is **not** best. By the pre-set rule, the recipe becomes the worst single sound. **Open question for the freeze:** a single-sound score could be noisier against listener 1–5 ratings; there is no rating data to check this.
  - **3c categories.** Spoken errors are hard for every ear (AUC 0.45–0.67 by type). Hindi nasal is near chance for every ear. Tamil IC "place" on T2 is 0.46.
  - **3d controlled.** worst-10% vs mean (xnpx) is about 0 on spoken errors and +0.006 [+0.003, +0.009] on T1. Robust word matching changes nothing on T4 / D3, where every pair word was an exact match; it only matters for odd inputs (stress test).
  - **Sweep figure done:** `pronunciation_phase3_studies/results/sweep.png` (re-drawn after Tamil).
- **06:05: Phase 2 ALL DONE at 05:25 (MMS Tamil self-check OK). Phase 3 re-run: Tamil final.** Reproduction check OK (MMS T2 0.565, T1 0.656; IC 0.542 / 0.834).
  - **3a ear, Tamil.** By the fixed rule the pick is **IndicConformer**, but by only +0.001 on D2 [-0.044, +0.043]: a coin flip. MMS is slightly better on spoken-error test T2 (0.565 vs 0.541) and word ID T4 (0.870 vs 0.860), all within noise. Vakyansh clearly worst.
  - **3b Tamil.** Worst single sound wins dev again. For MMS it helps **spoken errors too**: T2 +0.054 [+0.016, +0.094], 3 errors +0.089 [+0.046, +0.135]; text errors T1 +0.207, human +0.169.
  - **Post-hoc (NOT pre-registered; `posthoc.py` -> `results/posthoc.txt`): compare ears when all use the worst single sound.**
    - Tamil: **MMS beats IndicConformer on spoken errors**: D2 +0.079 [+0.032, +0.131], T2 +0.070 [+0.017, +0.119], T2 3 errors +0.070 [+0.017, +0.119]. IC still wins text errors (T1 -0.103, human -0.139).
    - **Big caveat:** D2/T2 audio is MMS-TTS and the MMS ear is the same model family, so this may be a same-family advantage, not better hearing. Needs a non-MMS TTS (Indic Parler, T3) or human mispronunciations to settle.
    - Hindi: IC ≥ xnpx everywhere except 3-error T2 (+0.014, noise); spoken-error gaps include 0.
  - **3c Tamil.** "place" (retroflex/dental) is the weak contrast for all ears (T4 word ID: MMS 0.53, IC 0.56; length and gemination 0.92-1.00).
  - Figure re-drawn with Tamil.
- **Freeze options for you (I changed nothing):**
  - (a) keep as submitted (xnpx Hi / MMS Ta, worst-10%);
  - (b) by the pre-set rules: IC both languages + worst single sound (both IC leads are within noise);
  - (c) my suggestion: **worst single sound** (clear, test-confirmed gain), **IC for Hindi**, **keep MMS for Tamil** (ties IC at the pre-set recipe, and beats it on spoken errors at the new recipe, with the MMS-TTS caveat). Open risk for all: one-sound score vs listener 1-5 ratings is untested.
- **06:17: Phase 3e speed (Pareto) done.** Folder `pronunciation_phase3e_timing/`, `results/timing.jsonl`.
  - Setup: 20 clean T2 clips per ear (about 200-250 s of audio), 3 CPU threads, warm-up clip excluded.

  | Ear | Params | s per 10 s audio | Peak RAM | Load |
  |---|---|---|---|---|
  | xnpx (Hi) | 315M | 0.62 | 3.3 GB | 1 s |
  | IC (Hi) | 600M | 0.49 | 2.7 GB | 6 s |
  | Vakyansh (Hi) | 95M | 0.37 | 2.1 GB | 1 s |
  | MMS-1b (Ta) | 965M | 1.70 | 4.8 GB | 2 s |
  | IC (Ta) | 600M | 0.78 | 2.6 GB | 6 s |
  | Vakyansh (Ta) | 95M | 0.34 | 1.9 GB | 1 s |

  - All are far faster than real time. The GOP step is negligible next to the model forward pass.
  - MMS is the slowest and heaviest (about 2× IC in Tamil), but speed does not decide anything here.
  - The pronunciation README says "3-4 s per 10 s Tamil". That figure includes file reading and the first-call overhead. The 1.7 s here is the warm compute only.
- **06:40: Phase 6, explanations measured** (`pronunciation_phase6_explain/`, `explain.py` -> `results/summary.txt`).
  - Method: the flags are rebuilt exactly as the package makes them (GOP < -2, worst first, top 3). The error word comes from a text diff; it agrees with D2's stored `error_words` on every row. 95% CIs bootstrap over sentences.
  - Main result: one spoken error, test T2. "Hit@1" = the top flag is in the mispronounced word.

  | | Hit@1 (package flags) | Hit@1, worst sound, no threshold | Chance (random sound) | Right contrast when word is right | Clean clips flagged |
  |---|---|---|---|---|---|
  | xnpx Hi | 0.21 | 0.26 [0.19, 0.33] | 0.06 | 0.77 | 72% |
  | IC Hi | 0.19 | 0.27 [0.21, 0.35] | 0.06 | 0.83 | 31% |
  | MMS Ta | 0.28 | 0.35 [0.27, 0.43] | 0.09 | 0.95 | 57% |
  | IC Ta | 0.15 | 0.25 [0.19, 0.32] | 0.09 | 0.83 | 34% |

  - **Flags point at the right word 3-5× more often than chance, and usually name the right contrast** (77-95% vs chance about 35-40%). This is a measured, reportable explainability result.
  - **But on one spoken error they are right only 1 time in 4 to 1 in 3.** With 3 errors, Hit@1 is 0.55 (xnpx), 0.71 (MMS) and 0.48-0.52 (IC).
  - When the error is in the text (T1), Hit@1 is 0.76-0.90 for every main ear, including our human speakers.
  - **False alarms are high for our ears:** 57-72% of clean clips get at least one flag, vs 31-34% for IC. The -2 threshold suits IC's GOP scale better. If explanations ship, the threshold should be set per ear on dev (D2 k0 vs k1). That would be a small, legitimate change, but it is not done.
  - Vakyansh: its GOPs are always below -2, so it flags everything and is useless here.
  - Time accuracy is NOT measured. The flag times come from the same alignment that locates the word, so the check would be circular; it needs hand-marked times.
- **06:45: T3 started (in the roadmap): Indic Parler-TTS spoken errors** (`pronunciation_t3_parler/`, own venv). It tests whether the Tamil MMS lead is just the MMS-TTS family match.
  - Design: same as T2. The first 100 of T2's sentences per language, with the same errors. Recommended speakers: Rohit (Hindi), Jaya (Tamil). Each sentence's three versions share one seed.
  - Verdict rule fixed in `evaluate.py` before scoring:
    - HOLDS if the CI for MMS - IC (worst sound, one error) is above 0;
    - GONE if the point difference is <= 0;
    - otherwise INCONCLUSIVE.
  - Synthesis is about 20 s per clip on MPS, so done at about 09:50. Scoring with 6 ear runs and the evaluation then start automatically (about 20 min).
- **Next (needs you):** the freeze choice (a/b/c above). After that: phase 7 integration (with tests, stress and regression), freeze, packaging. Optional: a per-ear flag threshold on dev; Indic Parler T3 audio to test the MMS-TTS caveat.

- **Done 00:20 (Nov 28): teammate's branch `part4/final-best` updated and verified.** It is on GitHub in 3 commits:
  - `6009e07`: the old `pronunciation_scorer/` is replaced by `pronunciation/`, and `baselines/` and `scoring/` are added. The README is updated.
  - `bde951a`: the report's pronunciation parts now describe the submitted scorer. P6 is kept as a non-adopted experiment (its numbers are on Kathbath, with text errors). New section 5.3 has the IndicConformer comparison.
  - `645e01b`: README note that the regression and stress checks need folders that are not in the pruned branch.

  **Checked on a fresh clone from GitHub:**
  - 27/27 tests pass.
  - All 4 CLIs start.
  - No large files or private info.
  - 5 Hindi clips re-scored identically to the validated run (scores and words).

  Tamil real audio was not re-run, because of memory; the code is byte-identical. The teammate must `git pull` before submitting.
- **Done 23:55: `part_4_pronunciation_pipe/` built for the team lead.** It is a copy of the frozen scorer (still xnpx Hindi + MMS Tamil, worst-10%), with one PS-format command, the baselines, the PS scoring code and `experiments/` (code + results of every experiment, with an index). 26/26 tests pass inside it, size 1.4 MB. It is a copy: if `TTSCOMP/pronunciation/` changes after phase 3a, re-copy it.
- **Solved 23:12:** the queue had stalled. The resume script unpaused the Tamil run, but the Hindi run (PID 42971) was the one left paused, so the queue waited from about 21:32 to 23:12. Replaced it with `resume_sequential2.sh`. No results were lost.

**RESULT, mispronounced-audio test (Part 4 case: wrong audio, correct text), 20:35.** IndicConformer's big lead disappears:

| One-error AUC | Our system | IndicConformer | Difference [95% CI] |
|---|---|---|---|
| Hindi | 0.550 | 0.581 | -0.031 [-0.069, +0.005] |
| Tamil | 0.565 | 0.542 | +0.023 [-0.019, +0.063] |
| Hindi, 3 errors | 0.694 | 0.678 | +0.016 [-0.021, +0.056] |
| Tamil, 3 errors | 0.714 | 0.700 | +0.015 [-0.031, +0.062] |

- **A tie.** IndicConformer's 0.13-0.18 lead on *text* errors was mostly a text prior (it dislikes misspelled text), not better hearing. This is a reportable finding.
- **Our worst-10% recipe adds about nothing on this test** (IndicConformer +0.002; our ears about 0).
- **Everyone is weak on one spoken error (~0.55),** partly because MMS-TTS often doesn't audibly say the written error.
- **Caveat:** MMS-TTS audio favours our Tamil MMS ear.
- **So there is no clear winning ear.** Phase 2 now includes our old ears too, and the formal choice is made on dev set D2 (phase 3a).

- **Phase 1 data: core sets done (19:40).** Folder `pronunciation_data_v2/`.
  - ✅ D1, FLEURS validation with errors in the text: 208 Hindi and 308 Tamil clips (dev).
  - ✅ D3, our own PART_FOUR_DATASET: 300 clips; 23 human minimal-pair clips with a known answer (dev).
  - ✅ T5, real-speech Tamil word ID on Kathbath: 1,437 items, 20 speakers.
  - ✅ D2 and T4 audio: 1,300 MMS-TTS clips. D2 is 150 validation sentences × 3 versions per language; T4 is 100 word-ID pairs per language, spoken both ways. Done at 19:40.
  - Later: Indic Parler versions (T3, a TTS family nothing is tuned on) and OmniVoice clones of our speakers saying known errors. These start after the CPU frees up.
- **Plan to beat IndicConformer written:** `beat_indicconformer_plan.md`. It separates the ear (acoustic model) from our recipe, compares candidate ears on one benchmark, and adds a small learned layer trained on TTS-made mispronunciations.
- **Sanity check of the test audio:** some spoken errors are clearly audible (फलों → पलों heard as "परों"). Others don't come through (सहिथ is heard as सहित). Those items add the same noise for every scorer, so the comparison stays fair, but absolute AUCs will be lower.

**Unseen-audio result (FLEURS test + our own speakers, never in IndicConformer's training):** IndicConformer still wins clearly.

| One-error AUC | Our system | IndicConformer | Difference [95% CI] |
|---|---|---|---|
| Hindi FLEURS (primary) | 0.669 | 0.800 | -0.132 [-0.158, -0.108] |
| Hindi, our speaker | 0.703 | 0.807 | -0.104 [-0.175, -0.023] |
| Tamil FLEURS (primary) | 0.656 | 0.834 | -0.178 [-0.200, -0.155] |
| Tamil, our speaker | 0.656 | 0.884 | -0.228 [-0.279, -0.165] |

Kathbath (leaked, for reference): Hindi 0.738 vs 0.868, Tamil 0.660 vs 0.842, Hindi word ID 0.895 vs 0.940.

**Open question:** in these tests the error is written into the *text* and the audio is correct, so it may be IndicConformer's text prior (it dislikes misspelled words) rather than its hearing. Part 4 is the reverse: the text is correct and the *audio* is wrong.

## Next
- **Full roadmap to the final scorer:** `roadmap.md`. About 3 working days; most model runs go overnight.
- D, E, F: missing evidence, rigour pack, freeze.
- Nothing is committed to git yet.

## Done
- 2026-11-27: **Mispronounced-audio test done** (`pronunciation_audio_errors/`). See the result in "Now".
- 2026-11-27: **B done: both baselines run on held-out audio.** IndicConformer (declared) beats our system on unseen FLEURS and on our own speakers, not only on Kathbath. Folders: `pronunciation_baseline_indicconformer/`, `pronunciation_baseline_unseen/`.
- 2026-11-27: **MMS round-trip baseline regression passed.** The fixed version gives identical scores on all 213 PART_4_DS clips, and the same word decisions, now written as words.
- 2026-11-27: **Full evaluator runs end to end on the final dataset.** It gave 900 rows (300 clips × 3 criteria), a pronunciation score on every clip, and a valid word on all 115 minimal-pair rows (91% heard as the target word).
- 2026-11-27: **B, IndicConformer baseline built** (`TTSCOMP/baselines/pron_indicconformer_gop.py`). It is exactly what the team declared to the judges: CTC GOP from IndicConformer, with the word from the higher CTC likelihood and "unclear" on a tie. It uses the model's own tokenizers, which are pinned and hash-checked, and match its vocabulary 256 of 256. The stress test passes: 22 awkward rows, every row filled.
- 2026-11-27: **Evaluator crash fixed.** The placeholder audio reader now falls back to `soundfile`, so one odd WAV can no longer stop the run. Both reference files read correctly.
- 2026-11-27: **HF access to IndicConformer:** granted (you clicked Agree), and the model is downloaded (MIT licence, revision `2a77d305`).
- 2026-11-27: **Placeholder replaced.** `tts_evaluator.py` now calls the real pronunciation scorer, with a pronunciation row for every clip (the placeholder only gave rows for minimal-pair clips). 27 tests pass.
- 2026-11-27: **Bug found in the midterm baseline.** It wrote `predicted_word` as the column name ("target_word") instead of the word, so 52 of its 69 word answers would score as wrong. Fixed in `TTSCOMP/baselines/pron_mms_roundtrip.py`; the old folder is untouched.
- 2026-11-27: **Stress test passed.** 22 awkward inputs all gave a score and a valid word. Limit: .m4a audio can't be read and gets a neutral score.
- 2026-11-27: **Regression check passed.** The new package reproduces the old validated scores on 248 clips exactly.
- 2026-11-27: **A, tool built.** One command for Hindi (phonemes) and Tamil (letters). There is never an empty score, and every minimal-pair row gets a word.
- 2026-11-27: **C, PS scoring code built.** It covers agreement, word ID and pairwise ranking, with the Appendix A bootstrap. It matches the PS worked example exactly.
