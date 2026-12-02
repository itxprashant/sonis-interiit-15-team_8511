# Part 4 pronunciation scorer (frozen system, per-language routing)

**Routing (the frozen system, branch `part4/finalhybrid`).** Hindi uses the **Option C** engine (IndicConformer GOP)
with the clip score `ranker_rescaled` (below; `--aggregate worst1` gives the single-worst-sound score). Tamil uses
the **P6 scorer** by default (`--tamil_method p6`); `--tamil_method optionc` runs MMS letters through the Hindi clip score
(with `--aggregate worst1`: MMS letters, single worst sound). Tamil `predicted_word` is the same `mms_tam` rule in both. The route of every clip
is written to the `route` column of `--details` and to `routing` in `scores.run_info.json`. Kathbath TEST (210
clips per language, real speech with written-in errors, speaker-cluster bootstrap), from the P6 study (its numbers ship as
`pronunciation/appendixA/results/p6_optionc_summary.csv`; the method is summarised in `docs/PART4_FINAL_METHODS.md`):

| | Hindi | Tamil |
|---|---|---|
| One-error AUC, Option C, single worst sound (28 Nov; not the shipped Hindi score, see below) | **0.982** [.971, .990] | 0.868 [.817, .910] |
| One-error AUC, P6 | 0.962 [.948, .976] | **0.928** [.905, .952] |
| Word ID (2,101 Hindi / 458 Tamil items) | Option C **0.940**, P6 0.922 | `mms_tam` 0.841 (P6 ensemble 0.832) |

Caveats: the routing was chosen per language from these Kathbath TEST results, so it is selected on the same set it is
reported on; Kathbath is real speech with errors written into the text, not TTS audio, and says nothing about
listener ratings; Tamil P6 needs three models (MMS-1b-all, `cdactvm/w2v-bert-tamil_new`, and the **gated**
IndicConformer, loaded from a local snapshot only, never downloaded and no token is read or printed); the live
end-to-end check of the new Tamil path is described under "Checks" (Tamil P6).

Scores how correctly a Hindi or Tamil clip pronounces its intended text, and decides which word of a
minimal pair was spoken. Nothing is trained: two public CTC models are read directly, with no
language model, so a mispronounced word is not "fixed" by the recogniser.

| Language | Acoustic model | Symbols |
|---|---|---|
| Hindi | `ai4bharat/indic-conformer-600m-multilingual` @ `2a77d305` (MIT; gated: accept the terms on the Hub) | its own 256 BPE pieces (tokenizer pinned by SHA-256) |
| Tamil, `--tamil_method optionc` (and `predicted_word` in both modes) | `facebook/mms-1b-all` @ `3d33597e`, `tam` adapter (CC-BY-NC-4.0, research use) | Tamil letters |
| Tamil, `--tamil_method p6` (default clip score) | `mms_tam` (the row above) + `cdactvm/w2v-bert-tamil_new` @ `e21e77a7` (MIT, public) + IndicConformer CTC head, Tamil (the Hindi row's model; local snapshot of `fd8f3422` or `2a77d305`, same CTC files) | Tamil letters (two models), IndicConformer word pieces (greedy longest match, as P6 cached them) |

Option C was frozen 2026-11-28, chosen on dev data in `experiments/pronunciation/pronunciation_phase3_studies/` (summary in
`docs/pronunciation/overnight_results_28nov.md`; full story in `docs/pronunciation/README.md`). The earlier system (xnpx phonemes for Hindi, worst-10% score) is kept behind
the ablation switches below.

## Setup

```bash
# from the repository root
python3.11 -m venv pronunciation/.venv
pronunciation/.venv/bin/pip install -r pronunciation/requirements.txt
```

The models download from the Hugging Face Hub at the pinned revisions on first use, about 6 GB. IndicConformer
is gated: log in (`huggingface-cli login`) after accepting its terms. Its two tokenizers (a few hundred kB) are
fetched once from the pinned IndicVoices commit and checked against their SHA-256.
After that, set `HF_HUB_OFFLINE=1`. The SHA-256 of every checkpoint file is in `freeze.txt`.

**Download links (pinned revisions; check the files against `freeze.txt`).** This table covers the pronunciation models;
every checkpoint of Part 4 (naturalness, speaker similarity and the three baselines too) is in the Part 4 README,
[section 1.5 "Public checkpoints (download links)"](../README.md#15-public-checkpoints-download-links), and `python tools/prefetch_models.py --group core|pron` downloads them all.

| Model | Used for | Link |
|---|---|---|
| `ai4bharat/indic-conformer-600m-multilingual` @ `2a77d305` (gated) | Hindi (Option C); P6 fallback snapshot | https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual/tree/2a77d305038dfc502fd9464e7d028b90381976cb |
| `ai4bharat/indic-conformer-600m-multilingual` @ `fd8f3422` (gated) | Tamil P6 IndicConformer CTC head (tried first) | https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual/tree/fd8f34220a2838ef80c6d2d63df09686e149dd0d |
| IndicConformer tokenizers (`hi_256`, `ta_256`) | Hindi and P6 word pieces | https://github.com/AI4Bharat/IndicVoices/tree/1d4c3cf3842760e6a03c7f8bac5de30a2740a956/artifacts/tokenizers |
| `facebook/mms-1b-all` @ `3d33597e`, `tam` adapter | Tamil P6 and `optionc`; Tamil `predicted_word` | https://huggingface.co/facebook/mms-1b-all/tree/3d33597edbdaaba14a8e858e2c8caa76e3cec0cd |
| `cdactvm/w2v-bert-tamil_new` @ `e21e77a7` | Tamil P6 | https://huggingface.co/cdactvm/w2v-bert-tamil_new/tree/e21e77a7dd38161a2bb90be07dcaeabb1767bb28 |
| `xnpx/wav2vec2-large-xlsr-ipa-phonemes` @ `b49467ed` | ablation only (`--hindi-model phoneme`) | https://huggingface.co/xnpx/wav2vec2-large-xlsr-ipa-phonemes/tree/b49467edc29244a0deb63afeca52f137f88ecc90 |

## Run

```bash
pronunciation/.venv/bin/python -m pronunciation.score \
    --input_manifest path/to/inputs/manifest.csv --output_scores scores.csv \
    [--details details.csv] [--explanations explanations.csv] [--device cpu]
```

- **Input.** The Part 4 manifest. Only `clip_id, audio_path, language, text` are required; `target_word` and `contrast` mark a minimal-pair item. Audio paths are resolved against the manifest's folder, then its parent. Any format libsndfile reads (WAV, FLAC, MP3, OGG) at any sample rate is accepted, mono or stereo.
- **Output.** `clip_id, criterion, score, predicted_word`, with `criterion = pronunciation`: one row per manifest row, in manifest order.
- **Guarantees** (a missing output zeroes Part 4):
  - `score` is always a number in [0, 1]. A clip that cannot be scored gets the neutral score 0.5. Causes include unreadable or too-short audio, a text with no checkable sound, or an unsupported language. Each case is listed in `scores.run_info.json` and in `--details`.
  - **Input guards (hybrid branch).** Before scoring, audio shorter than 0.1 s, non-finite, near-silent (RMS < 1e-4) or with a nearly stationary 20 ms energy envelope (white noise, a steady tone) is rejected for Hindi and for all three Tamil P6 models. The row gets `status = fallback: ValueError: ...` in `--details`, the neutral score above, and is listed in the run info (`fallbacks`); the thresholds are recorded there under `input_guards`. The Tamil P6 run first checks that the gated IndicConformer snapshot exists, so a missing snapshot fails at once, naming the model and `--tamil_method optionc`.
  - `predicted_word` is filled on every minimal-pair row, with the word exactly as the manifest writes it. It is `unclear` only when scoring that row failed because its audio is non-speech, silent or shorter than 0.1 s (the input guards); otherwise never, because the PS scores it by exact match and on clear speech `unclear` is always wrong (experiment `pronunciation_unclear_tau`).
- **`--details`.** Engine, status, number of checked sounds, how the pair word was found, the log-likelihood margin, and `route` (`hindi:optionc`, `tamil:p6`, `tamil:optionc`).
- **`--tamil_method {p6,optionc}`** (default `p6`). Tamil clip scorer; `--aggregate` only affects Option C paths. The Tamil P6 score is exp(mean log q) (a monotone map of P6's score, in (0, 1]); the neutral fallback is the same 0.5. If the gated IndicConformer snapshot is not in the local Hugging Face cache (or `PRON_IC_SNAPSHOT`), a Tamil P6 run stops at start-up with a message that says so and names `--tamil_method optionc`; it never silently falls back.
- **`--explanations`.** Up to 3 doubtful sounds per clip, each with its word, the rival it was closer to, the contrast type, its GOP and its time in the audio. This is the PS's optional "explained scores" direction.
- **Speed.** On a laptop CPU (3 threads, warm), about 0.5 s per 10 s of audio for Hindi and 1.7 s for Tamil,
  plus model loading (`pronunciation_phase3e_timing/`).

## How it works

1. **Rivals.** Every sound with a PS contrast partner gets rival texts:
   - aspiration (प/फ);
   - retroflex vs dental (ट/त);
   - vowel length;
   - nasal vowel;
   - double consonant.

   Each rival is the intended text with that one sound swapped (`gop_core.ortho_edits`). Tamil has place, length and gemination; Tamil script does not write voicing.
2. **GOP.** GOP_i = log P(intended text | audio) − max over the rivals at i of log P(rival | audio), from CTC on the model's frame posteriors. The rival is made on the written text and then encoded into the model's symbols (IndicConformer's BPE pieces for Hindi, letters for Tamil; with `--hindi-model phoneme`, Devanagari → IPA). A rival the model's symbols cannot distinguish is dropped.
3. **Clip score.** Hindi (default `--aggregate ranker_rescaled`, `ranker.py`): the mean GOP over the checked sounds as a z-score against native recordings (`ranker_model.json`), minus penalties for the worst sound (0.05 per unit of GOP below −1.5), a transcript mismatch (2.5 per unit of the per-frame CTC log-likelihood gap beyond 0.8) and a high noise floor (12 per unit of the frame-RMS 10th/90th percentile ratio above 0.25); an adjusted logit of at least −5 maps to [0.56, 1), a lower one to (0, 0.25). `--aggregate worst1`: sigmoid(GOP) of the single worst checked sound, so one wrong sound in a long sentence shows fully. On dev data this beat the mean of the worst 10% (and every other share tried) for every model; on unseen test sentences it adds +0.13 to +0.22 one-error AUC when the error is in the text, and +0.054 [+0.016, +0.094] for Tamil when the error is in the audio. It is not measured against listener ratings.
4. **`predicted_word`.** Compare log P(text with `target_word`) against log P(text with `contrast`), whichever fits better. `words.py` finds the pair word even when it is inflected, written with a spelling variant (nukta, chandrabindu, zero-width characters), surrounded by punctuation, or when the text contains the contrast word instead. If the two texts are identical for the model, or the word cannot be found at all, the answer is the word the text itself contains.


## Tamil P6 (default Tamil clip score)

Code `p6_tamil.py`, constants `p6_tamil_choice.json` (verbatim copy of the P6 study's frozen `p6_choice_ta.json`; not re-tuned):

1. Three Tamil CTC models, one after the other (each is freed before the next is loaded, for laptop RAM; the CTC log-posteriors of all Tamil clips are cached per model, then scoring is only CTC arithmetic): `mms_tam`, `cdac_ta`, IndicConformer Tamil.
2. For every contrast edit, GOP = log P(intended) − log P(edit), per model. An edit that a model's symbols cannot tell from the intended text is skipped for that model; a position is scored by the models that can score it.
3. Each model's GOP is divided by its typical scale (8.82 / 10.67 / 12.96) and multiplied by their mean, then averaged per edit.
4. Per position, the most dangerous rival (minimum) after a calibration shift added before the sigmoid: **gemination +6, length +4, place +4** (the frozen Tamil values; Tamil has no aspiration or nasal contrast. The Hindi P6 study used +4 on every type; Tamil's DEV search picked these three).
5. q = sigmoid(GOP / 2); clip score = mean of log q over the worst 3% of positions (at least 1); the CLI reports exp of it.

**Tamil rivals.** P6 builds its rivals on the characters including the word gap and then encodes each rival per model (`ortho_edits`, the same edit table as Option C), whereas Option C's `LetterEngine` first drops letters outside the model vocabulary and discards an edit whose replacement is not in it. The two give the same rivals for text fully in the model's alphabet; they differ only for letters a model cannot write (P6 keeps those edits, encoded without the missing letter). P6's builder is kept for the Tamil P6 path; Option C's is untouched. IndicConformer Tamil pieces are P6's greedy longest match, not Option C's SentencePiece segmentation (the frozen scales were fitted on them).

## Ablation switches (controlled comparisons)

```bash
--hindi-model phoneme   # Hindi on the xnpx phoneme model (the earlier system)
--hindi-model letters   # Hindi on MMS-1b-all letters
--aggregate worst1      # sigmoid(GOP) of the single worst sound
--aggregate worst10     # mean of the lowest 10% of sigmoid(GOP), at least 3 (the earlier system)
--aggregate mean        # plain mean of sigmoid(GOP)
```

The frozen system uses the defaults (`ic`, `ranker_rescaled`). `--hindi-model phoneme --aggregate worst10` reproduces
the earlier system exactly (regression check below).

## Checks

All passed on 28 Nov 2026 for the frozen system (outputs in `validation/`). The shipped configuration (Hindi `ranker_rescaled`) was run in full on `PART_FOUR_DATASET`
(300/300 rows, no fallback): `../scoring/validation/README.md`. Datasets: `PART_FOUR_DATASET/` is in
this branch; `PART_4_DS_full/` is on `main`.

| Check | Command (from the repository root) | Result |
|---|---|---|
| Unit and contract tests (no models) | `pronunciation/.venv/bin/python -m pytest pronunciation/tests baselines/tests scoring/tests -q` | 30 passed |
| Hindi engine = declared baseline | `python -m pronunciation.tests.check_ic_equivalence --manifest ../PART_4_DS_full/inputs/manifest.csv` | 140 Hindi clips × 3 aggregations identical |
| Earlier settings reproduce the stored earlier outputs | score `PART_4_DS_full` with `--hindi-model phoneme --aggregate worst10`, then `python -m pronunciation.tests.check_against_stored --new details.csv` | 284 clips, max score difference 0, same words |
| Frozen system, full run, our test set | `python -m pronunciation.score --input_manifest PART_FOUR_DATASET/inputs/manifest.csv ...` → `validation/optionC_partfour_*` | 300/300 rows in order, no fallback, a valid word on all 115 minimal-pair rows |
| Frozen system, full run, regression set | same on `PART_4_DS_full` → `validation/optionC_part4full_*` | 284/284 rows |
| Stress (odd formats, languages, spellings, failures) | `python -m pronunciation.tests.make_stress --source PART_FOUR_DATASET --out validation/stress_optionC`, score it, then `python -m pronunciation.tests.check_stress --dir validation/stress_optionC` | all contract checks passed (6 deliberate failures got the neutral score) |
| Tamil P6 arithmetic vs P6's own stored scores (cached log-posteriors, no model) | `python -m pronunciation.tests.check_p6_tamil_cached` (needs the P6 study folder; `--p6_dir`) | see "Tamil P6 verification" below |
| Routing (fake engines) | `python -m pytest pronunciation/tests/test_routing.py -q` | Hindi to Option C, Tamil to P6, `--tamil_method optionc` restores old Tamil |
| Checkpoints match the freeze | `python -m pronunciation.freeze --check` | see `freeze.txt` |

`validation/part4full_*` and `validation/stress/` are the stored outputs of the earlier system (the regression
reference). Scores are low in absolute terms (the confidence of the worst sound in a paragraph); the PS compares
rankings, so only the order matters.

## Evidence (experiment folders; code and results kept with the pronunciation experiments, not in this pruned branch)

| Folder | What it shows |
|---|---|
| `pronunciation_baseline/` | the MMS-1b-all ASR round-trip baseline |
| `pronunciation_gop_kathbath/` | GOP vs that baseline on native Kathbath speech with written-in errors |
| `pronunciation_gop_improve/` | worst-10% beats the plain mean |
| `pronunciation_phoneme_hindi/` | Hindi phonemes beat letters: one-error AUC 0.738 vs 0.680 |
| `pronunciation_wordid_kathbath/` | real-speech word ID, Hindi: 0.895 phonemes vs 0.876 letters vs 0.755 baseline |
| `pronunciation_phoneme_tamil/`, `pronunciation_zipa/` | the Tamil phoneme models that lost to letters |
| `pronunciation_baseline_unseen/`, `pronunciation_audio_errors/` | vs the declared IndicConformer baseline: IndicConformer wins when the error is written into the text (FLEURS test AUC 0.80 vs 0.67 Hi, 0.83 vs 0.66 Ta), but the two **tie** when the error is in the audio (0.550 vs 0.581 Hi, 0.565 vs 0.542 Ta; both 95% CIs include 0). We do not claim to beat the baseline. |

## Tamil P6 verification (status)

- **Done (no model loaded):** the Tamil P6 arithmetic (own edit builder, per-model symbol conversion, scaled combine, shift, worst-3% mean log q) was re-run on P6's cached CTC log-posteriors for all 900 Kathbath Tamil rows (k0/k1/k3 of 300 clips) and reproduces P6's stored `p6_choice` scores with a maximum absolute difference of 3.6e-15 (Spearman 1.0): `python -m pronunciation.tests.check_p6_tamil_cached`.
- **Done live (29 Nov to 1 Dec 2026):** the live Hindi before/after comparison (24 rows, identical to the Option C code of 28 Nov, words included) and the live Tamil P6 run against P6's stored scores (16 Kathbath rows, max abs difference 4.8e-7): `docs/final_verification.md` items 4 and 5. The whole system end to end on all 300 clips of `PART_FOUR_DATASET` (three Tamil models loaded from disk, 0 fallbacks): `scoring/validation/`; between two runs the Tamil P6 scores differ by about 1e-6.
- The Hindi code path is unchanged; the only visible change in its outputs is the extra `route` column in `--details`.
