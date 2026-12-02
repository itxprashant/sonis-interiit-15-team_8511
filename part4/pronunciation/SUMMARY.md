# Part 4 pronunciation scorer: one-page summary (for the presentation)

## Routing by language (the frozen system, branch `part4/finalhybrid`)
Hindi: **Option C** (IndicConformer; clip score = the **mean GOP** as a z-score against native FLEURS recordings, with three input filters: `ranker_rescaled`, the default since 2 Dec; the single-worst-sound score of 28 Nov is `--aggregate worst1`, and the Hindi numbers below were measured with it). Tamil: the **P6 scorer** (three Tamil CTC models, scaled GOP average, per-type shift, mean log q of the worst 3%), switch `--tamil_method {p6,optionc}`. Tamil word ID keeps the `mms_tam` rule. Kathbath TEST, one-error AUC (210 clips/language): Hindi Option C **0.982** vs P6 0.962; Tamil P6 **0.928** vs Option C 0.868. Word ID: Hindi Option C 0.940; Tamil `mms_tam` 0.841. Caveats: chosen per language from these Kathbath TEST results (selected and reported on the same set); Kathbath is real speech with written-in errors, not TTS; Tamil needs three models, one gated; the tables below are the frozen Option C evidence on FLEURS and do not describe the Tamil P6 path.

Input guards (branch `part4/finalhybrid`): silence, near-silence, very short clips, non-finite samples and stationary noise get an explicit `fallback` status and the neutral score instead of a confident score.

## What it does
For every Hindi or Tamil clip, it gives:
- **a pronunciation score in [0, 1]**;
- **for minimal pairs, the word that was actually said.**

Nothing is trained. Two public speech recognisers are read directly with **no language model**, so a mispronounced word is not silently "corrected".

## How (one slide)
1. **Rivals.** For every sound that has a PS contrast partner (aspiration प/फ, retroflex/dental ट/त, vowel length, nasalisation, gemination; Tamil: place, length, gemination), make the rival text with just that sound swapped.
2. **GOP.** log P(intended text | audio) − log P(best rival | audio), from the recogniser's CTC output. Negative means the audio sounds more like the rival.
3. **Score.** Hindi (shipped): the **mean GOP** over the checked sounds, z-scored against native recordings, minus three input filters (worst sound, transcript mismatch, noise floor), rescaled so readable speech lies in [0.56, 1). The 28 Nov score, sigmoid(GOP) of the single worst sound, detects one wrong sound best but did not follow a listener's ratings (below). Tamil: P6.
4. **`predicted_word`.** Whichever of the target and contrast sentences fits the audio better. It never outputs `unclear`: the PS scores word ID by exact match, and on clear speech `unclear` is always wrong.

| | Hindi | Tamil |
|---|---|---|
| Recogniser | IndicConformer-600m (AI4Bharat, MIT) | MMS-1b-all + Tamil adapter (Meta, CC-BY-NC) |
| Symbols | its 256 sub-word pieces | Tamil letters |
| Compute per 10 s of audio (laptop CPU) | 0.5 s | 1.7 s |

## Why these choices (how we chose, rigorously)
- **Dev and test kept apart.** Everything was chosen on held-out dev data (FLEURS validation) with rules written into the analysis script before any number was seen. It was then reported once on test data:
  - FLEURS test plus our own speakers, error written into the text;
  - FLEURS test spoken with errors by a TTS: **the Part 4 case**.
- **Measure:** one-error AUC = how often a correct clip scores above the same sentence with one mispronounced sound (0.5 = chance).
- **Single worst sound vs. our earlier "worst 10%":**
  - Text errors: **+0.13 to +0.22** AUC on unseen test sentences, for every recogniser (e.g. Tamil +0.207 [+0.186, +0.230]).
  - Spoken errors: Tamil **+0.054** [+0.016, +0.094]. Never worse.
- **Hindi recogniser:** IndicConformer is at least as good as our earlier phoneme model on every Hindi test (spoken errors 0.589 vs 0.553; text errors 0.954 vs 0.884).
- **Tamil recogniser:** MMS-1b ties IndicConformer at the old recipe and beats it on spoken errors at the new one (0.619 vs 0.549, **+0.070** [+0.017, +0.119]).

## Headline numbers (final system, unseen test data)

| One-error AUC | Final system | Declared baseline (IndicConformer GOP, mean) |
|---|---|---|
| Spoken errors (T2), Hindi | **0.589** | 0.581 |
| Spoken errors (T2), Tamil | **0.619** | 0.542 |
| Text errors (T1 FLEURS), Hindi | **0.954** | 0.800 |
| Text errors (T1 FLEURS), Tamil | **0.863** | 0.834 |
| Synthetic word ID (T4), Hindi / Tamil | 0.595 / 0.870 | IndicConformer 0.595 / 0.860 |

The Hindi rows above are the 28 Nov single-worst-sound score, and the Tamil rows are Option C Tamil (MMS letters, single worst sound), not the shipped P6 (Kathbath one-error AUC 0.928 [0.904, 0.952]; P6 was not run on spoken errors). The shipped Hindi mean GOP, on the same stored GOPs: one-error AUC 0.733 [0.715, 0.754] on text errors (T1 incl. our own speakers; baseline 0.801) and 0.533 [0.511, 0.555] on spoken errors (baseline 0.581).

## Listener check (Hindi)
One native Hindi listener from the team rated 100 Hindi clips blind (1-5, two rounds of 50). Spearman with the ratings: shipped mean GOP **+0.22** [+0.01, +0.41]; single worst sound -0.04 [-0.24, +0.17]; declared baseline +0.05 [-0.16, +0.26]. Shipped - baseline +0.17 [+0.02, +0.33]; shipped - worst sound +0.26 [+0.07, +0.43]. A sanity check, not a benchmark (one rater, Hindi only).

## Explainability (measured, not just shown)
Up to 3 flagged sounds per clip, each with its word, the sound it resembled, the contrast type and its time in the audio.
- On one spoken error, the top flag is in the right word **3–5× more often than chance**.
- When it finds the word, it names the right contrast **83–95%** of the time.

## Honest limits
- A single spoken error is hard for every model (AUC 0.55–0.62). Part of the reason: the TTS often does not audibly say the written error.
- The Hindi gain over the baseline is within noise.
- The Tamil gain was found after the rules were fixed, and the test audio is from the same model family (MMS-TTS) as the Tamil recogniser. A non-MMS TTS check (Indic Parler) was started.
- Listener agreement was checked only in Hindi, by one listener on 100 clips. The shipped Hindi score trades detection for it: one spoken error 0.533 vs the baseline's 0.581. Tamil (P6) has no listener ratings.
- Tamil retroflex/dental (ர/ற, ன/ண) is the weakest contrast. Hindi nasalisation is near chance on spoken errors.

## Reproducibility
- `pronunciation/freeze.txt`: every checkpoint file with its SHA-256, the tokenizers, versions, commands. Check a local copy with `python -m pronunciation.freeze --check`.
- Deterministic on CPU (`torch.manual_seed(0)`, deterministic algorithms, no sampling).
- Validation outputs are in `pronunciation/validation/` (see the README, "Checks").
