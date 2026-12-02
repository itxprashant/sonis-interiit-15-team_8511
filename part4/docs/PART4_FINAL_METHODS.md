# Part 4 final methods (branch `part4/finalhybrid`)

Hindi and Tamil TTS evaluation: naturalness, pronunciation, speaker similarity. This branch holds the best-evidenced
method per criterion, with the input-validation guards of the `p4-method-alternative` branch. Base: `part4/finalbestclaude`
(0c8efdb). The research evidence files cited below live in the research
checkout (`results/`, `PART4_BEST_METHODS.md`, `PART4_BRANCHES_METHODS_AND_EXPERIMENTS.md`), not on this branch.

## 1. Methods and CLI lines

| Criterion | Method | CLI (from the repository root) |
|---|---|---|
| Naturalness (1-5) | **`e31_raw`** (default, headline); **E52** is the supplementary scorer (`--model e52`), which degrades loudly to `e31_raw` when the Audiobox auxiliary features are missing. Short-input check (< 250 ms), silent / non-finite check, edge-silence trim (50 ms margin, only when >= 500 ms remain), jitter penalty (up to 2.0 points). | `python -m naturalness.score --input_manifest M.csv --output_scores nat.csv [--model e52 --aux_cache cache.npz]` |
| Speaker similarity | **CAM++ + ECAPA** (`campp_ecapa`, top-50 AS-norm, calibrated match probability, explanations CSV), edge-silence trim, overlap / expressive-shift note on high matches (warning only). | `python -m speaker_similarity.score --input_manifest M.csv --output_scores spk.csv --method campp_ecapa` (explanations: `spk_explanations.csv` next to the scores) |
| Pronunciation | **Hindi: Option C** engine (IndicConformer GOP; clip score `ranker_rescaled`). **Tamil: P6** (MMS Tamil + CDAC w2v-BERT + IndicConformer CTC head, worst 3%). **Tamil word ID: `mms_tam` rule.** Shared input guards; Tamil snapshot check runs first. | `python -m pronunciation.score --input_manifest M.csv --output_scores pron.csv --details d.csv [--explanations e.csv]` (`--tamil_method optionc` = MMS letters only) |

## 2. Measured benchmark numbers (existing result files, not re-measured here)

Naturalness (held-out; source `results/exp_e52_test.csv`, `results/exp_e52_verdict.json`, `PART4_BEST_METHODS.md`):

| Metric | e31_raw | E52 | UTMOS22 |
|---|---:|---:|---:|
| GEN composite | 0.709 | 0.721 | 0.412 |
| SpeechArena Exam Hindi / Tamil | 0.574 / 0.642 | 0.628 / 0.617 | 0.667 / 0.417 |
| Real > TTS mean AUC | 0.911 | 0.918 | 0.154 |
| Blizzard 2015 system-ranking Spearman | -0.283 | +0.095 | +0.433 |

`e31_raw` is the headline because no E52 variant passed the pre-declared adoption rule (experiments E55 and E56,
`docs/e55/`, `docs/e56/`): E52's GEN gain is +0.012 [-0.020, +0.044] and it loses 0.025 on Tamil SpeechArena at about 28 s
per clip against 1.2 s. E52 stays as the supplementary scorer for its Blizzard natural-versus-TTS AUC gain; UTMOS22 ranks
Blizzard systems better than either; E53/E54 were also re-evaluated and not adopted. The jitter penalty was verified on a stress clip only; GEN was not re-run with it.

Speaker (source `PART4_BEST_METHODS.md` section 3, `results/speaker_similarity_*.csv`): 85.6% cross-recording top-1
retrieval (Hindi 79.5%, Tamil 95.3%), 1.94% equal error rate (WavLM-SV: 42.8% / 7.2%), unseen corpora 93.8-99.5%,
IndicF5 clone identification 78.2% top-1.

Pronunciation (Kathbath test, 210 clips per language, errors written into transcripts; source
`pronunciation/appendixA/results/p6_optionc_summary.csv`, the P6 study's summary):

| Metric | Option C | P6 | Route |
|---|---:|---:|---|
| Hindi one-error AUC (single worst sound; the shipped Hindi clip score is the mean GOP, `ranker_rescaled`: 0.733 on FLEURS text errors) | 0.982 | 0.962 | Option C |
| Hindi word ID (2,101 items) | 94.0% | 92.2% | IndicConformer |
| Tamil one-error AUC | 0.868 | 0.928 | P6 (+0.060, paired 95% interval about +0.027 to +0.098) |
| Tamil three-error AUC | 0.967 | 0.984 | P6 |
| Tamil paired win rate | 86.4% | 95.7% | P6 |
| Tamil word ID (458 items) | 84.1% | 83.2% | `mms_tam` rule |

## 3. Fallback behaviour

| Situation | Behaviour | Where visible |
|---|---|---|
| Naturalness: unreadable, < 250 ms, silent or non-finite clip | score 3.0, one row per clip | stderr `[fallback] id: reason` |
| Naturalness: Audiobox / UTMOSv2 features missing for a clip | that clip is scored with `e31_raw` (the head E52 is built on) | stderr `[e52->e31_raw] id: ...` and a final count |
| Naturalness: E52 cannot load at all | whole run uses `e31_raw` | stderr `DEGRADING THE WHOLE RUN to e31_raw` |
| Naturalness: UTMOSv2 package absent | UTMOS substitutes for UTMOSv2 inside E52 (existing behaviour) | stderr `[e52] utmos2 not in --aux_cache ...` |
| Speaker: unreadable, < 500 ms, silent reference or probe | neutral raw score, blank match probability | explanations CSV `No comparison` with the reason |
| Pronunciation: unreadable, < 100 ms, silent, near-silent, non-finite, stationary-envelope audio, or no checkable sound | the neutral score 0.5; minimal-pair rows still get a word (`unclear` when the audio is non-speech, silent or under 0.1 s) | `--details` `status` = `fallback: ...`; run-info `fallbacks`; `route` column keeps the routing |
| Tamil P6 when the gated IndicConformer snapshot is absent | exit with an error naming the model and `--tamil_method optionc`; no scores file, no silent fallback, no download, no token read or printed | the check runs before MMS and CDAC load |

The run-info JSON next to the pronunciation scores records the routing (including the `route` values and word-ID rule)
and the guard thresholds (`input_guards`: min 0.1 s, RMS >= 1e-4, finite samples, 20 ms frame log-RMS std >= 0.06 and
p95-p10 >= 0.15).

## 4. Robustness checks and results

Full protocol: `docs/final_verification_protocol.md`; results: `docs/final_verification.md`. Summary there. Automated
tests are listed in section 6.

## 5. Known limits

- **Overlapping or alternating speakers can still match the enrolled speaker.** The speaker scorer verifies voice
  similarity, not that the clip contains only that speaker; the overlap / expressive-shift note is a warning on a wide
  pitch range and does not change the score. In the earlier stress test an equal-RMS overlap matched both references
  at 96.4% / 91.9%.
- **The routing was chosen from Kathbath test results** (controlled errors in read speech). Generalization to unseen
  TTS errors was not measured; Hindi agreement with listener ratings was checked once (one native Hindi listener from the team, 100 clips: Spearman +0.22 [+0.01, +0.41] for the shipped mean-GOP score, +0.05 for the baseline); Tamil was not checked against ratings.
- **P6 (Tamil) has not been tested on spoken errors (decision: keep P6, state the limit).** Three reasons the Kathbath
  advantage (one-error AUC 0.928 against 0.868) may overstate P6 on TTS: IndicConformer, one of P6's three models, was
  trained on Kathbath, so Kathbath numbers are leaked for anything that contains it; text-error tests reward
  IndicConformer's language prior; and on spoken errors (a TTS system saying the error with the text correct, the Part 4
  case) MMS beat IndicConformer for Tamil by +0.070 [+0.017, +0.119] at the same recipe, a result from the pronunciation
  team's spoken-error set that this branch has not reproduced. P6 itself was never run on spoken errors. If that run is done
  and P6 is worse, `--tamil_method optionc` is the one-flag fallback.
- **No listener-rated, end-to-end benchmark was run for the hybrid.** Guards and the jitter penalty were checked on
  small stress sets only (21 + 12 adversarial rows, 24 live rows per language); they are heuristics for bad inputs.
- The stationary-envelope guard is a heuristic: very flat but real speech could in principle be rejected (none seen).
- Tamil P6 needs a local snapshot of the gated IndicConformer (not redistributable); without it use
  `--tamil_method optionc`. The Hindi IndicConformer loads its pinned revision from the local Hugging Face cache and, as
  before, downloads it if absent.
- Speaker `--method campp_ecapa` needs the SpeechBrain/WeSpeaker dependencies and the cohort file shipped under
  `speaker_similarity/models/`.
- E52 live Audiobox features need the separate `.venv_indicf5` environment or a precomputed `--aux_cache`;
  otherwise the run degrades to `e31_raw` (and says so).

## 6. Reproduce

Automated tests (no model loaded): `python -m pytest pronunciation/tests scoring/tests baselines/tests naturalness/tests`.
Live verification: the commands in `docs/final_verification_protocol.md` (each model job under
`tools/heavy_lock.py <label> --poll 2 -- <cmd>`, `HF_HUB_OFFLINE=1`; on Windows `PYTHONPATH` entries are separated by `;`).
Cached P6 regression: `python -m pronunciation.tests.check_p6_tamil_cached`.
Dependencies: `requirements.txt`, `pronunciation/requirements.txt`, `requirements-naturalness-aux.txt`.
