# Conversational naturalness (Part 4 optional direction)

This tool scores **how conversational a clip sounds**, from 0 (read aloud) to 1 (conversational), for Hindi and Tamil. The PS optional direction it answers: *"judge if speech sounds conversational, not read."*

It writes its own CSV. The Part 4 output contract has no conversational criterion, so these scores are never added to the Part 4 scores.

```sh
python3.11 -m venv conversational/.venv
conversational/.venv/bin/pip install -r conversational/requirements.txt
cd conversational && .venv/bin/python predict.py --manifest clips.csv --out scores.csv
```

**Input:** a CSV with `clip_id, audio_path, language (hi|ta), text`.

**Output:** `clip_id, wpm, conversational, delivery`.

| Score | What it is |
|---|---|
| `conversational` | **The main score.** Full audio + timing; trained on real speech and on OmniVoice TTS; calibrated |
| `delivery` | Audio low-passed at 400 Hz + timing, real speech only. It **cannot hear the words**, so it judges style from rhythm, pitch and voice alone |

Both are calibrated probabilities of the conversational class (50/50 prior), not a human-rated degree. A score is left empty when the clip has fewer than 4 words, almost no sound, a text that cannot be aligned, or another language.

**Runtime and models:**
- **Hardware:** CPU or GPU. On CPU, the first run downloads `microsoft/wavlm-large` (about 1.3 GB) and uses `facebook/mms-1b-all`. Both revisions are pinned in `extract.py`.
- **Trained weights:** `models/metric_*.joblib`. SHA-256 below.
- **Changing locations:** model and data paths can be overridden with `CONV_*` environment variables (see `common.py`, `extract.py`, `predict.py`).

## How it works

1. **Timing features** (`common.features`). MMS-1b-all CTC force-aligns the text to the audio. About 30 statistics come from the word timings, measured between the first and last sound, so clip length and edge silence don't count:
   - **rate:** words per minute and syllables per second, with and without pauses;
   - **rhythm:** how the local rate varies;
   - **pauses:** share of time paused, pauses per syllable, pause lengths.

   They're normalised per language.
2. **Audio features** (`extract.Encoder`). WavLM-large, one layer averaged over time (mean and standard deviation, 2,048 numbers):
   - the **full** audio (layer 16), or
   - audio **low-passed at 400 Hz** (layer 12). This keeps pitch, intonation, rhythm and loudness but removes most of the words, so the model cannot use wording as a shortcut.
3. **Classifier** (`metric.Net`). A small MLP (dropout, 256 hidden units, dropout 0.5, one output) on the standardised features plus a language flag.
   - **Loss:** binary cross-entropy, read (0) vs extempore (1).
   - **Augmentation,** the same random recipe for both classes: speed 0.7–1.5×, a phone line, noise and gain. So speed or recording quality alone can't decide.
   - **Selection:** the epoch is chosen on a separate selection split.
4. **Calibration** (`metric.calibrate`). Platt scaling per language on a separate calibration split, with real and TTS clips weighted equally and the classes balanced.

**Final models:**
- **`conversational` (`full/tts`):** also trained on OmniVoice TTS pairs (same text and voice, read vs conversational tone).
- **`delivery` (`delivery/real`):** trained on real speech only.

## Data

- **Training:** IndicVoices Hindi and Tamil, Read vs Extempore. Splits are speaker-disjoint and made by us, because the official train and valid splits share speakers. Clip lengths are matched between the classes, and clip duration is never a feature.
- **Never trained on:** IndicVoices two-person Conversation; Rasa (expressive studio speech recorded to prompts); Kathbath read vs Vaani spontaneous; read speech sped up 0.8, 1.25 and 1.5×; Indic Parler-TTS tone pairs.
- **TTS pairs** (`tts_make.py`): OmniVoice, where the tone comes from a read vs an extempore reference clip of one speaker; Indic Parler-TTS, where the tone comes from a written description.

## Results (95% CIs, bootstrap over pairs, 1,000 resamples, seed 0)

| Final `conversational` model | OmniVoice test, Hindi (300 pairs) | OmniVoice test, Tamil (300) | Parler, Hindi (100) | Parler, Tamil (99) |
|---|---|---|---|---|
| Pairs ranked correctly (conversational version higher) | **0.927** [0.893, 0.957] | **0.957** [0.933, 0.977] | 0.530 [0.430, 0.630] | 0.677 [0.586, 0.768] |
| Balanced accuracy at 0.5 | 0.793 [0.763, 0.823] | 0.818 [0.788, 0.850] | 0.480 [0.450, 0.510] | 0.576 [0.540, 0.611] |
| AUC over all clips | 0.857 [0.830, 0.882] | 0.914 [0.895, 0.934] | 0.509 [0.470, 0.551] | 0.598 [0.539, 0.655] |
| Within-pair gap (conversational − read) | +0.41 [+0.37, +0.44] | +0.57 [+0.53, +0.62] | −0.01 [−0.04, +0.02] | +0.12 [+0.07, +0.16] |
| Calibration error (ECE) | 0.044 | 0.090 | 0.303 | 0.381 |

- **Real speech, unseen IndicVoices test speakers** (95% CI over speakers): conversational model balanced accuracy **0.940** [0.928, 0.951] (Hindi, 197 speakers) and **0.961** [0.952, 0.970] (Tamil, 297 speakers); AUC 0.985 / 0.993; calibration error 0.052 / 0.022. The words-blind delivery model: 0.864 [0.843, 0.882] / 0.937 [0.925, 0.947]. Two-person conversation, never trained on, scores like extempore (median 0.97 / 0.99); read speech scores 0.09 / 0.01.
- **Full vs words-blind model on OmniVoice:** the full model is better. AUC +0.06 [+0.04, +0.09] in Hindi and +0.08 [+0.06, +0.10] in Tamil; pairs +0.08 [+0.03, +0.13] in Hindi.
- **Speed control** (delivery model): read speech sped up 1.25× is called conversational 19% (Hindi) / 14% (Tamil) of the time; 1.5×, 30% / 17%. Speed alone mostly does not fool it.

### Parler, the only unseen TTS, is a weak test
- **Timing,** on all 200 Parler pairs: the "conversational" prompt changes the speaking rate by only **+0.9% [−0.2%, +2.1%]** (Hindi) and **+4.3% [+2.1%, +6.3%]** (Tamil), with the same number of pauses. Real extempore speech is about 30% faster than read speech.
- **Listening:** in a blind A/B check (one listener, 8 Hindi pairs), the listener picked the conversational-prompted version in 6 of 7 decided pairs (p = 0.12), but rated both tones as mostly read (2.9 vs 2.0 out of 5).

So Parler barely changes its delivery when asked to sound conversational. The metric's near-chance Parler result therefore mostly reflects the test data. A small non-timing difference that a listener partly hears is missed by the full model.

## Limits
- **Generalisation to unseen TTS systems is not established.** OmniVoice was used in training, and Parler barely produces conversational speech.
- **TTS tone labels come from prompts,** not from listeners.
- **The output is separate** from the Part 4 scores.

## Reproducing
| Step | Script |
|---|---|
| Alignment and features | `extract.py` |
| Real-speech models | `train.py` |
| TTS pairs | `tts_make.py`, `tts_features.py` |
| Final models, calibration, report | `metric.py before`, then `metric.py train` |
| Prediction | `predict.py` |

- **Seed:** 4 (`common.SEED`).
- **Reproduction check:** run locally on CPU with these files, the scores match the training run's scores on all 399 Parler clips (mean difference 0.0004–0.0006, correlation 1.000).

**Frozen weights (SHA-256):**
```
3c01f49ba9c1795a9125b132e82ea16de36d715eb402f291f151acb199b29c07  models/metric_conversational.joblib
832ddfec9047a9130a9e40c1686d794f29a739e7331d8072dde2c281c672fbe8  models/metric_delivery.joblib
microsoft/wavlm-large @ c1423ed94bb01d80a3f5ce5bc39f6026a0f4828c ; facebook/mms-1b-all @ 3d33597edbdaaba14a8e858e2c8caa76e3cec0cd
```
