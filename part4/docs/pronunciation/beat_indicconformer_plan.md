# Plan: beat the IndicConformer pronunciation baseline

> **Historical document**, written during the work and kept as it was. Folder names such as `pronunciation_phase2_dump/` refer to `experiments/pronunciation/<folder>/` in this repo; `TTSCOMP/` is the repo root. The story in one place: [README.md](README.md).


Written 2026-11-27. Status of every step is tracked in `decision_log_28nov.md`.

## Where we stand

- **The declared baseline is ahead.** IndicConformer CTC GOP (`TTSCOMP/baselines/pron_indicconformer_gop.py`) beats our scorer on audio it never trained on. One-error AUC: Hindi FLEURS 0.800 vs 0.669, Tamil FLEURS 0.834 vs 0.656. All CIs exclude 0.
- **Our scorer has no learned part.** It is GOP on two frozen CTC models (Hindi xnpx phonemes, Tamil MMS letters) with our recipe:
  - PS-contrast rivals;
  - worst-10% aggregation;
  - robust word matching;
  - explanations.
- **What our tests measured so far:** errors written into the *text*, with correct audio. Part 4 is the reverse (correct text, wrong audio). The mispronounced-audio test (`pronunciation_audio_errors/`) measures the Part 4 case directly.
- **What the PS lets us do:**
  - Change our system freely until the freeze. Only the *baseline* is fixed.
  - Use any open model with a research licence.
  - The baseline does not change our points; every measure is absolute. So the goal is simply the scorer that agrees best with listeners.
  - We must show a **controlled comparison**: the same evaluator with our contribution removed, on the same held-out audio.

## The key idea

**Separate the acoustic model (the "ear") from our recipe (what we do with it).**
- **The ear is replaceable.** IndicConformer may simply be a better ear: 600M parameters, trained on far more Indian speech than xnpx or MMS.
- **Our contribution is the recipe, and possibly a learned layer on top.**

If IndicConformer's ear is best, we use it inside our recipe. The baseline is then exactly "our system with our contribution removed", which is the controlled comparison the PS asks for.

## Step 1: Is IndicConformer's win real hearing? (running now)

**Test:** mispronounced audio, fixed correct text, with four scorers on the same audio:

| Scorer | Ear | Recipe |
|---|---|---|
| S | ours (phonemes / letters) | ours (worst-10%) |
| S_mean | ours | plain mean |
| IC | IndicConformer | plain mean (the baseline) |
| IC_w10 | IndicConformer | ours (worst-10%) |

**How to read it:**
- **IC > S here too:** IndicConformer is the better ear. Go to step 2 with IndicConformer as the leading candidate.
- **S ≥ IC here:** IndicConformer's earlier lead was a text prior, a misspelled rival that looks unlikely as text. Our ear stays. The report explains why text-error AUC flatters ASR-trained models.
- **IC_w10 vs IC:** does our recipe help on IndicConformer's ear? This is the future controlled comparison.

**Caveat:** the audio is MMS-TTS, the same family as our Tamil letter model, so the Tamil result is biased towards us. Hindi (xnpx) is not.

## Step 2: Pick the best ear with a fixed benchmark (1–2 days)

"Is IndicConformer the best we can use?" We don't know until we test the alternatives on one benchmark.

**Benchmark** (fixed before scoring; every test set is unseen by every model):

| Test | What it measures | Data |
|---|---|---|
| B1, primary | Hearing audio errors | mispronounced audio, fixed text (step 1's set, plus a second TTS so we're not tied to MMS-TTS) |
| B2 | Word ID on real speech | FLEURS word-ID items, built like the Kathbath Hindi test (real-word partners only) |
| B3 | Errors written into the text | FLEURS + our speakers (done for S and IC) |
| B4 | Practical | speed per 10 s clip, licence, gating, frozen hash |

**Candidates (all open, all CTC, so they slot into the same recipe):**

| Model | Languages | Licence | Note |
|---|---|---|---|
| `ai4bharat/indic-conformer-600m-multilingual` | hi, ta | MIT (gated) | the baseline's ear |
| `ai4bharat/indicwav2vec-hindi` | hi | Apache-2.0 (gated) | wav2vec2 CTC on IndicCorp speech |
| `Harveenchadha/vakyansh-wav2vec2-hindi-him-4200` / `-tamil-tam-250` | hi / ta | MIT | open CTC models trained on 4,200 h Hindi / 250 h Tamil |
| `xnpx/wav2vec2-large-xlsr-ipa-phonemes` | hi | Apache-2.0 | our current Hindi ear |
| `facebook/mms-1b-all` | hi, ta | CC-BY-NC | our current Tamil ear |
| `bodhan-ai/indic-transcribe-core` | 25 langs | "other", check | recommended on the IndicConformer card; NeMo; check the licence and whether CTC is exposed |

**Rules:**
- Check each model's training data for overlap with the test sets. FLEURS *test* and our own speakers are safe; Kathbath is not.
- Pick per language. The best Hindi ear may differ from the best Tamil ear.
- Whisper-style models are out: they decode with a language model, which is the exact failure the PS describes.

## Step 3: Remove the text prior from subword ears (half a day)

Subword models like IndicConformer score a misspelled rival low partly because its pieces are rare. In Part 4 the text is always correct, so this prior doesn't help detect errors. It can only add noise when the TTS says a rival that happens to be a common word.

Two training-free fixes to test on B1/B2:
- **Character-level pieces:** compute the intended and rival likelihoods with the text split into single-character pieces where the vocabulary has them, so every candidate is spelled the same way.
- **Free-decoding normalisation (classic GOP):** divide by the best-path likelihood with no text constraint, so a score says "how much worse than the ear's own best guess" instead of "how likely is this spelling".

## Step 4: Add a small learned layer (2–3 days). This is our first learned part.

We can now make **unlimited labelled mispronunciations**: a TTS speaks a sentence with a known PS-contrast error, so the label is free. That's enough to fit a small, transparent model, not a deep net.

- **Inputs per checked sound:**
  - the GOP from each good ear (e.g. IndicConformer and xnpx, or IndicConformer and MMS letters);
  - contrast type (aspiration, place, length, nasal, gemination);
  - position in the word;
  - duration of the aligned segment;
  - how many rivals.
- **Model:** logistic regression, one per language: "is this sound mispronounced?".
- **Clip score:** worst-10% of the predicted correctness, as now.
- **Word ID:** the same features on the two candidate words, plus the margin from each ear.
- **Training data:** two TTS families, e.g. MMS-TTS and Indic Parler-TTS, which we already run.
- **Testing:** on a family it never saw (OmniVoice), on our human speakers, and on FLEURS. This stops it learning one TTS's quirks.
- **Controlled comparisons for the report:**
  - fusion head vs the best single ear;
  - each ear removed;
  - contrast-type feature removed.

**Why this should beat the baseline:**
- **More than one ear.** Fusion helps when two ears make different mistakes. Our Kathbath data already hints at this: the phoneme model won on nasals, letters on gemination.
- **Calibrated per contrast type.** A GOP of −2 means something different for vowel length and for aspiration.
- **No text prior.** It is trained on cases where the text is right and the audio is wrong.

## Step 5: Tune for what is actually scored (when ratings exist)

The PS scores Spearman with listeners' 1–5 ratings and word ID against heard words. Before the freeze we have no listener ratings, unless the team rates `PART_FOUR_DATASET` for development (phase D in `submittable_save.md`). With those ratings we can:
- check that worst-10% (or a learned aggregation) tracks the 1–5 scale;
- check whether human recordings are scored above TTS, a known risk;
- set the `unclear` threshold if listeners use `unclear`.

## Decision rules (fixed now, so we can't fool ourselves)

1. **What we freeze:** the scorer with the best **B1 one-error AUC on unseen audio**, per language, unless it loses on B2 word ID with a CI excluding 0.
2. **Our learned layer** ships only if it beats the best single ear on the held-out TTS family *and* on human speech.
3. **The report shows:**
   - all three baselines (MMS round trip, IndicConformer, and our previous system);
   - the Kathbath leakage note;
   - the text-vs-audio-error distinction as a finding in its own right.

## Timeline (rough)

| When | What |
|---|---|
| Today | Step 1 result; decide the leading ear |
| +1–2 days | Step 2 model sweep and Step 3 prior fixes |
| +2–3 days | Step 4 fusion head, with held-out-TTS testing |
| Then | Freeze (`freeze.txt`), final runs, report section |
