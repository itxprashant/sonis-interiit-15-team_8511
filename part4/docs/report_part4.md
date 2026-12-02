# Part 4 report section: an automatic evaluator for Hindi and Tamil TTS

Notes for the Part 4 section of `report.pdf`. Every number is copied from a file in this branch (sources named in
brackets).

## 1. What was built

One command scores a manifest of clips on three axes, each a separate scorer with its own frozen model:

| Axis | Deployed method | Command |
|---|---|---|
| Naturalness | `e31_raw` (single-environment default); `E52` is the documented upgrade | `python -m naturalness.score --model e31_raw` (or `e52`) |
| Speaker similarity | `campp_ecapa` | `python -m speaker_similarity.score --method campp_ecapa` |
| Pronunciation and minimal-pair word ID | Hindi: Option C. Tamil: P6 clip score, `mms_tam` word ID | `python -m pronunciation.score` |

`scoring/run_part4.py` runs all three and `scoring/check_part4_output.py` validates the output
(`docs/END_TERM_RUNBOOK.md`).

## 2. Methods

**Naturalness.** Frozen `facebook/mms-300m`, layers 2, 3, 4 and 6, mean and standard deviation per layer, per-layer
nuisance-attribute projection (k = 2) that removes noise, channel and system-offset directions, then dual ridge heads.
Training data are 900 MANGO clips, 360 noise-augmented clips and 518 raw real-speech anchors (300 Vaani Hindi, 218 SLR127
Tamil). We use raw anchors because speech-restored anchors were memorised. `E52` adds a channel gate, a clean-human tier and
a guard that enables the UTMOS-based refinement for a language only where UTMOS is competent on DEV (enabled for Hindi,
disabled for Tamil).

**Speaker similarity.** WeSpeaker CAM++ (512-d) and SpeechBrain ECAPA-TDNN (192-d). Each cosine is normalised against a
440-clip cohort (top-50 symmetric AS-norm), the two are summed after dev z-scaling, and a dev logistic calibration gives a
probability and a four-trait explanation (median F0, F0 range, spectral tilt, vocal-tract length).

**Pronunciation.** Acoustic-only forced CTC. For each target sound the score is the log-likelihood of the text minus that of
its best single-contrast rival (aspiration, retroflex or dental, gemination, vowel length, nasalisation; Tamil also the three
liquid and three nasal pairs). Hindi (Option C) uses IndicConformer-600m; its clip score is the mean GOP as a z-score against native FLEURS recordings,
with three input filters (worst sound, transcript mismatch, noise floor; `ranker_rescaled`). The 28 Nov single-worst-sound
score stays available as `--aggregate worst1`. Tamil (P6) uses
`mms_tam`, `cdac_ta` and IndicConformer with per-type shifts (gemination +6, length +4, place +4, temperature 2) and takes
the mean of the worst 3% of sounds. Word ID picks the text or contrast with the higher likelihood.

**Robustness.** Input guards (length, finite samples, level), silence trimming, a loud fallback status in the output when a
model cannot run, and a snapshot check for the Tamil ensemble. Stress tests: 12 adversarial and 30 controlled cases, no
crash or NaN (`PART4_BEST_METHODS.md` sections 5 and 6, to be copied into `docs/`).

## 3. Results

All intervals are 95% bootstrap intervals under the end-term Appendix A protocol (item-level, 1,000 replicates,
SHA-256 seeded draws): `scoring/appendixA/` and `pronunciation/appendixA/`.

### 3.1 Naturalness

| Held-out test | `e31_raw` | `E52` | UTMOS22 |
|---|---|---|---|
| GEN | 0.709 | 0.721 [0.680, 0.758] | 0.412 |
| Real speech ranked above TTS, AUC (4 corpora) | .954 / .925 / .947 / .818 | .954 / .943 / .956 / .817 | .237 / .126 / .051 / .200 |
| Blizzard 2015, Spearman rho (overall) | -0.283 [-0.664, 0.087] | 0.095 [-0.306, 0.450] | 0.433 [0.070, 0.694] |

Reading. Our scorers rank real speech above TTS where UTMOS22 does not (its AUC is far below 0.5 on every corpus). On
Blizzard system ranking UTMOS22 is better and ours is not significantly different from zero, so we do not claim
state-of-the-art system ranking. `E52` over `e31_raw` (+0.012 GEN) is inside the interval; we report it as an upgrade of
uncertain value. `E52` needs UTMOSv2 (five folds, 24 s per clip on CPU, in a separate environment through `tools/make_utmosv2_cache.py`); without it UTMOS22 is substituted with a stderr warning (on 3 dev clips the scores differed by at most 0.005). **Choice: `e31_raw` is the headline.** A pre-declared experiment (E55, `docs/e55/`; protocol written before TEST was scored) compared `e31_raw`, `E52`, `E52` without UTMOSv2, an equal average of the two, a gate-only variant and a UTMOS22 blend. The rule: adopt a candidate only if its paired GEN gain over `e31_raw` has a 95% interval above zero, with no loss above 0.02 on SpeechArena, real-versus-TTS or MANGO and the noise check still passing. No candidate passed. `E52`'s GEN gain is +0.012 [-0.020, +0.044]; it loses 0.025 on Tamil SpeechArena; and it costs about 28 s per clip against 1.2 s. `E52` does gain on Blizzard natural-versus-TTS AUC (+0.062 [+0.045, +0.084]) and MANGO clean Tamil (+0.031 [+0.009, +0.056]), so it is reported as supplementary. The two exploratory variants `E53` (adds Tamil Distill-MOS) and `E54` (adds SSL-AASIST) were re-evaluated under the same rule (E56, `docs/e56/`; their test numbers were already published, so this is a re-evaluation with intervals, not a blind test) and also fail: GEN gain +0.006 [-0.028, +0.035] and +0.002 [-0.030, +0.035], and Tamil SpeechArena loss of 0.042 and 0.067. Both gain on Blizzard natural-versus-TTS AUC (+0.068 and +0.077 over `e31_raw`, intervals above zero); their extra cost was not measured.

### 3.2 Speaker similarity

| Test (296 speakers, 278 cross-recording queries) | `campp_ecapa` | WavLM-SV |
|---|---|---|
| Top-1 | 0.856 [0.817, 0.896] | 0.428 |
| EER | 0.0194 [0.0152, 0.0250] | 0.0719 |

Unseen corpora top-1: Kathbath-Hi 93.8%, Kathbath-Ta 97.6%, LAHAJA-Hi 98.7%, Vaani-Hi 99.5%. Voice-clone diagnostic
(IndicF5, 202 clones, cross-recording reference): 78.2% clone identification. A challenger (S6) lowers EER by an amount whose
interval excludes zero, but its top-1 difference includes zero, so it was not adopted. Limit: two overlapping speakers still
match the enrolled voice (97.3% on a 50/50 mixture); the explanation output flags the pitch spread.

### 3.3 Pronunciation (Kathbath test, 210 clips per language)

| Metric | Old scorer | P6 | Option C (single worst sound) | Deployed |
|---|---|---|---|---|
| Hindi one-error AUC | 0.738 [0.713, 0.765] | 0.962 | **0.982** [0.971, 0.990] | Option C engine with the mean-GOP clip score (`ranker_rescaled`); the 0.982 is the 28 Nov single-worst-sound score, not the shipped one (shipped: 0.733 [0.715, 0.754] on FLEURS text errors, §5) |
| Tamil one-error AUC | 0.666 [0.648, 0.688] | **0.928** [0.904, 0.952] | 0.868 | P6 |
| Hindi word ID | 0.895 | 0.922 | **0.940** [0.930, 0.950] | Option C |
| Tamil word ID | 0.841 | 0.832 | 0.841 [0.808, 0.873] | `mms_tam` rule |

The per-language routing was chosen from these same test results, and Kathbath is real speech with written-in errors, not
TTS, so the ordering may not transfer to TTS clips. Two further reasons for caution, which the pronunciation team found: IndicConformer, one of P6's three models, was trained on Kathbath, so the Kathbath numbers are leaked for anything that contains it; and on spoken errors (TTS saying the error with the text correct, the Part 4 case) MMS beat IndicConformer for Tamil by +0.070 [+0.017, +0.119]. P6 was never run on spoken errors. We keep P6 for Tamil and state this limit; `--tamil_method optionc` is the one-flag fallback. The live models were checked on 8 clips and 8 word-ID items per language
(Hindi byte-identical to Option C, Tamil P6 within 4.8e-7 of stored scores); the full 210-clip live rerun is not done.

## 4. Compute and data

Part 4 used 6.43 A100-80GB GPU-hours (UTMOSv2 2.50, an LLM-judge run 3.55, GPU timing runs of the Tamil P6 scorer 0.38) and
62.9 laptop CPU hours; speaker similarity used no GPU, and pronunciation only those timing runs. Audio: 13.3 h of listener-rated naturalness data, up to 27.8 h of native speech pool, 0.94 h test
inputs. Per-clip CPU time (Snapdragon X Plus, 4 threads, 10 s clip, partly loaded machine): `e31_raw` 1.18 s, `E52` 28.5 s (UTMOSv2 five folds 24.2 s), CAM++ + ECAPA 0.81 s, Hindi Option C 0.77 s, Tamil P6 13.2 s. On the Pareto frontier `e31_raw`, CAM++ + ECAPA and
Hindi Option C give most of the quality at low cost; the larger options (`E52`, the Tamil P6 ensemble at 2.2 B parameters)
buy +0.01 to +0.04 for 3 to 17 times the time. Full tables, six figures and the gap list: `docs/compute_and_pareto.md`.
Exclusions: teammates' runs, four held T1 GPU jobs, runs after 2026-11-29. Part 4's own runs only; the team report gives the team total.

## 5. Limitations

- No listener-rated end-to-end benchmark exists for the hybrid; claims rest on proxy tasks (real-versus-TTS, Blizzard,
  Kathbath).
- Hindi pronunciation: one native Hindi listener from the team rated 100 Hindi clips blind (1-5): Spearman with the shipped mean-GOP score +0.22 [+0.01, +0.41], with the single worst sound -0.04 [-0.24, +0.17], with the declared baseline +0.05 [-0.16, +0.26] (shipped - baseline +0.17 [+0.02, +0.33]); a sanity check, not a benchmark (one rater, Hindi only). The shipped Hindi mean GOP is a weaker single-error detector than the worst sound: one-error AUC 0.733 [0.715, 0.754] on text errors (worst sound 0.957, baseline 0.801) and 0.533 [0.511, 0.555] on spoken errors, below the baseline's 0.581 (-0.048 [-0.081, -0.016]); minimal pairs are handled by word ID, which is unchanged. The Tamil clip score (P6) has no listener ratings, so the two
  languages are scored differently.
- `E52` needs a separate UTMOSv2 environment and about 28 s per clip; its GEN gain is within noise and it is not the headline (E55). Part of the DEV gain of `E52` comes from a synthetic spliced-reference component that is not a test metric.
- Pooled-frame naturalness and speaker scores stay high on time-reversed speech, and a 1.25x speed-up breaks verification.
- Several earlier intervals (real-versus-TTS AUC for `E18`, `E20`, `E23`, `E37`) do not follow Appendix A and cannot be
  recomputed; those are marked in `pronunciation_p6/results/appendixA_audit.md`.
- Timing was taken on one laptop under shared load, so per-clip times are approximate.

## 6. Reproduction

Commit hash, model checksums, seeds and the one command per headline number are in the Part 4 section of the root
`freeze.txt` (with `pronunciation/freeze.txt`) and in the README.
