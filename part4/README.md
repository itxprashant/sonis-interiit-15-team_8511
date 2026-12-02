# TTSCOMP — Part 4: Non-Intrusive Speech Quality Evaluator (Hindi & Tamil)

Automated, CPU-capable command-line evaluator for **Hindi** and **Tamil** Text-to-Speech (TTS) across all three Part 4 criteria:

1. **Naturalness** ([`naturalness/`](./naturalness/)) — **`e31_raw`** (headline, default) and **`E52`** (supplementary multi-regime scorer, `--model e52`; it falls back to `e31_raw` when its auxiliary features are unavailable)
2. **Speaker Similarity** ([`speaker_similarity/`](./speaker_similarity/)) — **`campp_ecapa`** (WeSpeaker CAM++ + SpeechBrain ECAPA-TDNN with top-50 AS-norm + plain-language explanations)
3. **Pronunciation & Minimal-Pair Word ID** ([`pronunciation/`](./pronunciation/)) — forced-CTC Goodness of Pronunciation (GOP) with **zero ASR language model**: Hindi on IndicConformer-600m (BPE pieces), clip score = rescaled mean GOP with penalties (`ranker_rescaled`); Tamil on the P6 ensemble (MMS-1b letters + CDAC w2v-BERT + IndicConformer CTC head), mean of the worst 3%

For the complete Part 4 technical paper, methodology, experimental progression (`E1`–`E52`, `S1`–`S7`, `GOP` / `P6`), and benchmark results, see [`PART4_TECHNICAL_REPORT.md`](./PART4_TECHNICAL_REPORT.md).

---

## 1. Environment & Dependency Setup

**Linux, in two commands (from this folder).** `bash jobs/setup_envs.sh --prefetch` builds both environments from the
pinned requirement files (`.venv`, Python 3.14, and `pronunciation/.venv`, Python 3.11; CPU torch by default, a CUDA
wheel index through `TORCH_INDEX`) and downloads every pinned checkpoint with `tools/prefetch_models.py` (IndicConformer
is gated: accept its terms on the Hugging Face Hub and run `hf auth login` first). Then
`.venv/bin/python -m scoring.pool_manifests --inputs <released>/part4 --own_team <our team id> --out <manifest.csv>` pools the
other teams' released sets into one manifest (section 3.5), and
`bash jobs/run_outputs.sh <manifest.csv> <released seed>` checks that every checkpoint is cached, runs offline,
and writes the system and baseline outputs, `outputs.zip` and `outputs_hash.txt` (section 3.5; set `P4_CODE_COMMIT` to
the frozen commit so that `run_info.json` records it); on a cluster, submit that same command as a batch job. For the
released inputs, `python3 tools/safe_run/safe_run_part4.py --repo . --release <released inputs> --seed <released seed>
--code_commit <freeze commit>` runs the same frozen commands (`scoring.pool_manifests`, `scoring.make_part4_outputs`)
with three guards: non-UTF-8 team manifests are converted in a copy of the release, every team folder must be pooled,
and the outputs are scanned for identifying paths (`tools/safe_run/README.md`). Section 1.5
lists every checkpoint with its download link. The PowerShell commands below are the same steps on Windows.

Run all commands from the Part 4 folder (`part4/` in the team repository) using the project virtual environment (`.venv`).
Always call the `.venv` interpreter explicitly (`.venv\Scripts\python.exe ...`); a bare `python` is usually the system Python, which lacks the required packages and fails with errors such as `ModuleNotFoundError: No module named 'soundfile'`.

### 1.1 Core Environment (`.venv`)
```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
# Required by speaker similarity (CAM++ uses torchaudio.compliance.kaldi). No torchaudio build exists for the pinned
# torch 2.14.1 (newest: 2.11.1), so install it without dependencies; pip must not change torch:
.venv\Scripts\python.exe -m pip install --no-deps torchaudio==2.11.1
```
Key libraries: `torch`, `transformers`, `numpy`, `scipy`, `scikit-learn`, `soundfile`, `librosa`, `onnxruntime`, `av`.

### 1.2 SpeechBrain ECAPA Target Directory (for `speaker_similarity` `campp_ecapa`)
On Windows without a `torchaudio` build, install `speechbrain` with `--no-deps` into `data/speaker_similarity/pylibs` (an in-process `torchaudio` stub is used automatically):
```powershell
.venv\Scripts\python.exe -m pip install --no-deps --target data/speaker_similarity/pylibs `
  speechbrain==1.1.2 HyperPyYAML==1.2.3 ruamel.yaml==0.18.17 ruamel.yaml.clib==0.2.15
```

### 1.3 Audiobox Aesthetics & UTMOSv2 (`requirements-naturalness-aux.txt`, for `naturalness --model e52`)
`E52` uses Audiobox Aesthetics `PC`/`PQ` and optional 5-fold `UTMOSv2`:
- Install auxiliary packages in a compatible Python 3.10–3.12 env (`.venv_indicf5`):
  ```powershell
  .venv_indicf5\Scripts\python.exe -m pip install -r requirements-naturalness-aux.txt
  ```
- If `--aux_cache <npz>` supplies `aes_pc/<clip_id>`, `aes_pq/<clip_id>`, and `utmos2/<clip_id>`, no auxiliary package is needed at runtime.
- Otherwise, `naturalness/score.py --model e52` bridges `.venv_indicf5` for Audiobox `PC/PQ`, tries `utmosv2` in-process if installed, and otherwise logs `[e52] utmos2 not in --aux_cache and utmosv2 not installed; substituting z_ut for z_u2` to stderr and falls back cleanly.

### 1.4 Machine-Wide Heavy-Compute Lock (`tools/heavy_lock.py`)
On an 8-core / ~16 GB RAM laptop, running two speech-model jobs concurrently causes severe paging. Check or wrap heavy inference jobs with `tools/heavy_lock.py`:
```powershell
.venv\Scripts\python.exe tools/heavy_lock.py --status
.venv\Scripts\python.exe tools/heavy_lock.py my_job_label -- .venv\Scripts\python.exe <script_and_args>
```

### 1.5 Public checkpoints (download links)

Every public checkpoint that the frozen system and its baselines load, at the revision the code pins. The list is the one
in `tools/prefetch_models.py`, which reads the repository ids and revisions from the scorers' own modules.
`python tools/prefetch_models.py --group core` (in `.venv`) and `python tools/prefetch_models.py --group pron` (in
`pronunciation/.venv`) download them all; add `--check` to only verify the caches, `--with_ablation` (pron) for the
ablation model. IndicConformer is gated: accept its terms on the Hugging Face Hub and run `hf auth login` first.
SHA-256 values are those that `pronunciation/freeze.txt` or the code records for the main weight file; "not recorded"
means the checkpoint is pinned by its revision only. `python -m pronunciation.freeze --check` verifies every file of the
pronunciation models.

| Group | Model | Link | Pinned revision | Loaded by | SHA-256 of the main weight file |
|---|---|---|---|---|---|
| core | `facebook/mms-300m` | https://huggingface.co/facebook/mms-300m/tree/4ee317ce793c53dbc041fc4376c7558292dd38dc | `4ee317ce793c53dbc041fc4376c7558292dd38dc` | system naturalness, `naturalness.score --model e31_raw` (`naturalness/models.py`) | not recorded |
| core | WeSpeaker CAM++ `Wespeaker/wespeaker-voxceleb-campplus`, file `voxceleb_CAM++.onnx` | https://huggingface.co/Wespeaker/wespeaker-voxceleb-campplus/tree/acf623ad8ca746e50baa432255cf8fc57c669c45 | `acf623ad8ca746e50baa432255cf8fc57c669c45` | system speaker similarity, `speaker_similarity.score --method campp_ecapa` (`speaker_similarity/wespeaker_onnx.py`) | not recorded |
| core | SpeechBrain ECAPA-TDNN `speechbrain/spkrec-ecapa-voxceleb` | https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb/tree/0f99f2d0ebe89ac095bcc5903c4dd8f72b367286 | `0f99f2d0ebe89ac095bcc5903c4dd8f72b367286` | system speaker similarity, `campp_ecapa` (`speaker_similarity/embedders.py`) | not recorded |
| core | UTMOS22 strong (SpeechMOS port), file `utmos22_strong_step7459_v1.pt` | https://github.com/tarepan/SpeechMOS/releases/download/v1.0.0/utmos22_strong_step7459_v1.pt | release `v1.0.0` | naturalness baseline, `naturalness.score --model utmos` (`scoring/run_part4_baseline.py` checks the hash) | `38aa51ab79e2a4e09a1449758a4b37e9cbb2e8235a49662a732d33a9ba1e9bff` |
| core | `microsoft/wavlm-base-plus-sv` | https://huggingface.co/microsoft/wavlm-base-plus-sv/tree/feb593a6c23c1cc3d9510425c29b0a14d2b07b1e | `feb593a6c23c1cc3d9510425c29b0a14d2b07b1e` | speaker-similarity baseline, `speaker_similarity.score --method wavlm_sv` (`speaker_similarity/wavlm_sv.py`) | `pytorch_model.bin`: `e906bce2fa42fb497a1d1a9ecf81548adb7e03b12a5644e32d2f42f0d6500fad` |
| pron | `ai4bharat/indic-conformer-600m-multilingual` (gated) | https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual/tree/2a77d305038dfc502fd9464e7d028b90381976cb | `2a77d305038dfc502fd9464e7d028b90381976cb` (Tamil P6 also accepts `fd8f34220a2838ef80c6d2d63df09686e149dd0d`, byte-identical for every file in that snapshot) | system pronunciation: Hindi, and the CTC head of Tamil P6 (`pronunciation/models.py`, `pronunciation/p6_tamil.py`); pronunciation baseline (`baselines/pron_indicconformer_gop.py`) | ONNX weights split over many files under `assets/`; each file's SHA-256 is in `pronunciation/freeze.txt` |
| pron | `facebook/mms-1b-all` (model, configs, `tam` and `hin` adapters) | https://huggingface.co/facebook/mms-1b-all/tree/3d33597edbdaaba14a8e858e2c8caa76e3cec0cd | `3d33597edbdaaba14a8e858e2c8caa76e3cec0cd` | system pronunciation: Tamil P6 and Tamil `predicted_word` (`pronunciation/models.py`) | `model.safetensors`: `0f1d95ce43d27e03d5d8dd56c697c805460f967c793dd2cbec2e8e8012deda98`; `adapter.tam.safetensors`: `3c621a9f31f7397936ff261c0bc70ed81a802a3d9653016ca8e704bdbcf70004` |
| pron | `cdactvm/w2v-bert-tamil_new` | https://huggingface.co/cdactvm/w2v-bert-tamil_new/tree/e21e77a7dd38161a2bb90be07dcaeabb1767bb28 | `e21e77a7dd38161a2bb90be07dcaeabb1767bb28` | system pronunciation: Tamil P6 (`pronunciation/p6_tamil.py`) | `model.safetensors`: `639b67a330524ae331cd583432a231ed0aa20f779ca7e71e3a287f3fa4b10e6b` |
| pron | IndicConformer SentencePiece tokenizers `hi_256`, `ta_256` (`AI4Bharat/IndicVoices`) | https://github.com/AI4Bharat/IndicVoices/tree/1d4c3cf3842760e6a03c7f8bac5de30a2740a956/artifacts/tokenizers | commit `1d4c3cf3842760e6a03c7f8bac5de30a2740a956` | system pronunciation (Hindi, Tamil P6) and the pronunciation baseline; both check the hash | `hi.model`: `e6b66ffd63ffdf4700680297aea6d477f33f59e78354c4b7c72d3337396c8efd`; `ta.model`: `aa3d0faad52f823fbde45f10be5104dd96cf42670d27bbadefb9d64638c6dddf` |
| pron (`--with_ablation`) | `xnpx/wav2vec2-large-xlsr-ipa-phonemes` | https://huggingface.co/xnpx/wav2vec2-large-xlsr-ipa-phonemes/tree/b49467edc29244a0deb63afeca52f137f88ecc90 | `b49467edc29244a0deb63afeca52f137f88ecc90` | ablation only, `pronunciation.score --hindi-model phoneme`; not used by the frozen routing | `model.safetensors`: `fd52dd30a1807b91567f48fbd3c640d5be75fd3c0804d54b3e03564ab1e368ac` |

Not in this table: the supplementary naturalness scorer `--model e52` (section 1.3) and the optional directions
(section 3.4) load further models; their own READMEs name them. The default run (`scoring.run_part4`) uses neither.

---

## 2. Strict Input / Output CLI Contract

### 2.1 Input Manifest CSV (`--input_manifest`)
Must contain these 7 headers (unused columns for a given criterion may be empty):

| Column | Required? | Description |
|---|---|---|
| `clip_id` | Yes | Unique string identifier for the clip |
| `audio_path` | Yes | Path to audio clip (16 kHz mono WAV preferred; non-WAV decoded via PyAV in `speaker_similarity`; relative paths resolved against manifest directory) |
| `language` | Yes | `Hindi` or `Tamil` (`naturalness/score.py` also accepts `hi` / `ta`) |
| `text` | Pronunciation | Target text script the clip should speak |
| `reference_audio_path` | Speaker Sim | Path to reference speaker recording (empty if N/A) |
| `target_word` | Minimal pairs | Expected target word (empty if N/A) |
| `contrast` | Minimal pairs | Opposing contrast word (empty if N/A) |

### 2.2 Output CSV Contract (`--output_scores`)
- **Never skips a row & never emits `NaN`:** if an audio file is missing, silent (`RMS < 1e-4`), corrupt, or shorter than minimum duration, a neutral fallback score is written and a diagnostic line is printed to `stderr`.
- Columns:
  - `naturalness` & `speaker_similarity`: `clip_id, criterion, score`
  - `pronunciation`: `clip_id, criterion, score, predicted_word` (the `target_word` or the `contrast` word, exactly as the manifest writes it, on every minimal-pair row; `unclear` only when that row's audio is non-speech, silent or under 0.1 s; empty on other rows)

---

## 3. Running Each Part 4 Evaluator

### 3.1 Naturalness (`naturalness/score.py`)
Scores clips on a **1.0–5.0 MOS scale** (`neutral` fallback = `3.0000`).

| `--model` | Description | When to use |
|---|---|---|
| **`e52`** *(supplementary; degrades to `e31_raw` loudly on stderr if the auxiliary features are missing)* | Supplementary multi-regime scorer (`e31_raw` + `UTMOS` + `DSP` + `Audiobox PC/PQ` + optional `UTMOSv2`, DEV BVCC competence guard). `GEN 0.721`, Hi Exam `0.628`, Blizzard Hi `ρ +0.240`, Real > TTS `0.918`. | Optional extra: gains on Blizzard natural-vs-TTS AUC, not significant on GEN (experiment E55); about 28 s per clip |
| **`e31_raw`** *(headline, default)* | Frozen MMS-300m layers `(2, 3, 4, 6)` + per-layer NAP ridge + raw Vaani/SLR127 anchor distance. `GEN 0.709`, Real > TTS `0.911`. | Default; about 1.2 s per 10 s clip, single-`.venv` execution with zero external dependencies |
| `e10b_anc0`, `e9final`, `unified`, `utmos`, `mms-300m`, `wavlm-base-plus` | Historical baselines & ablation models | Benchmarking / comparison |

```powershell
# Headline (default)
.venv\Scripts\python.exe -m naturalness.score `
  --input_manifest path/to/manifest.csv `
  --output_scores outputs/naturalness.csv `
  --model e31_raw

# Supplementary: E52
.venv\Scripts\python.exe -m naturalness.score `
  --input_manifest path/to/manifest.csv `
  --output_scores outputs/naturalness.csv `
  --model e52

# With precomputed auxiliary cache (keys: aes_pc/<clip_id>, aes_pq/<clip_id>, utmos2/<clip_id>)
.venv\Scripts\python.exe -m naturalness.score `
  --input_manifest path/to/manifest.csv `
  --output_scores outputs/naturalness.csv `
  --model e52 `
  --aux_cache path/to/aux.npz

```

**All flags:** `--input_manifest` (req), `--output_scores` (req), `--model` (default `e31_raw`), `--models_dir` (default `models`), `--aux_cache` (default `None`).

---

### 3.2 Speaker Similarity (`speaker_similarity/score.py`)
Scores clip-vs-reference voice identity using **WeSpeaker CAM++** + **SpeechBrain ECAPA-TDNN** with top-50 cohort symmetric AS-norm (`campp_ecapa`, default in `params.json`).

```powershell
.venv\Scripts\python.exe -m speaker_similarity.score `
  --input_manifest path/to/manifest.csv `
  --output_scores outputs/speaker_similarity.csv `
  --method campp_ecapa
```

**Explanation side file (`<output_stem>_explanations.csv`):**
Written automatically alongside `--output_scores` (unless `--no_explain` is set). Contains `verdict`, `p_same` (dev-calibrated match probability), `models_agree`, per-trait comparisons (`f0_med_*`, `f0_range_*`, `tilt_*`, `vtl_*`), and a plain-language `summary`.

**All flags:** `--input_manifest` (req), `--output_scores` (req), `--method` (`campp_ecapa`, the default and the system; `campp_as`, `melbin`, `wavlm_sv`, `unispeech_sv`, `ecapa`, `combined`, `ensemble`, `pitch`; the development methods `ensemble_asnorm`, `ensemble_pitch` and `final` need AS-norm cohort files (`speaker_similarity/cohort_*.npz`) that are not shipped, and stop with an error without them), `--device` (default `cpu`), `--no_explain`.

---

### 3.3 Pronunciation & Minimal-Pair Word ID (`pronunciation/`)
Forced-CTC Goodness of Pronunciation (GOP), with **no ASR language model**, so a mispronounced word is not "corrected" by the recogniser. No model is trained; the Hindi clip score standardises mean GOP with statistics of native recordings (`pronunciation/ranker_model.json`).

| Language | Acoustic model (pinned) | Symbols |
|---|---|---|
| Hindi | `ai4bharat/indic-conformer-600m-multilingual` @ `2a77d305` (MIT; gated) | its 256 BPE pieces (tokenizer pinned by SHA-256) |
| Tamil, `--tamil_method p6` (**default** clip score) | `facebook/mms-1b-all` (`tam`) + `cdactvm/w2v-bert-tamil_new` @ `e21e77a7` + the IndicConformer CTC head (see `pronunciation/README.md`) | Tamil letters (two models), IndicConformer word pieces |
| Tamil, `--tamil_method optionc`; also Tamil `predicted_word` | `facebook/mms-1b-all` @ `3d33597e`, `tam` adapter (CC-BY-NC-4.0) | Tamil letters |

- **GOP per sound.** Every sound with a PS contrast partner (aspiration, retroflex vs dental, vowel length, nasalisation, gemination) is checked: GOP = log P(intended text | audio) − max log P(text with that one sound swapped | audio).
- **Clip score, Hindi (and Tamil `optionc`): `--aggregate ranker_rescaled`, the default (`pronunciation/ranker.py`).** The mean GOP over the checked sounds, as a z-score against native recordings of the language (`ranker_model.json`: weight 1 on `gop_mean`, 0 on the other stored features), minus three penalties: 0.05 per unit of the worst sound's GOP below −1.5; 2.5 per unit of the per-frame gap between the intended text's and the best unconstrained CTC log-likelihood beyond 0.8 (the audio says something else); 12 per unit of the frame-RMS noise floor (10th / 90th percentile) above 0.25. An adjusted logit of at least −5 maps to [0.56, 1) (readable speech), a lower one to (0, 0.25). `--aggregate worst1`: sigmoid(GOP) of the single worst checked sound.
- **Clip score, Tamil P6 (default):** the three models' scaled GOPs are averaged, shifted per contrast type, and the clip score is the mean of the worst 3% (`pronunciation/p6_tamil.py`); `--aggregate` does not apply.
- **`predicted_word`.** Whichever of the target and contrast sentences fits the audio better (τ = 0).

The scorer has its own pinned environment (Python 3.11). Every pronunciation result was produced with it, so use it for reproducible numbers:

```bash
python3.11 -m venv pronunciation/.venv
pronunciation/.venv/bin/pip install -r pronunciation/requirements.txt
pronunciation/.venv/bin/python -m pronunciation.score \
    --input_manifest path/to/manifest.csv \
    --output_scores outputs/pronunciation.csv \
    --explanations outputs/pronunciation_explanations.csv \
    --device cpu
```

- **Outputs:**
  - `outputs/pronunciation.csv`: `clip_id, criterion, score, predicted_word`. There is one row per manifest row, in manifest order, and `score` is always a number in [0, 1]. A clip that cannot be scored gets the neutral score 0.5 and is listed in `run_info`.
  - `outputs/pronunciation_explanations.csv`: up to 3 doubtful sounds per clip, each with its word, the sound it resembled, the contrast type, its GOP and its time in the audio.
  - `outputs/pronunciation.run_info.json`: model revisions, settings, manifest SHA-256, and any fallback clips.
- **Declared baseline:** `baselines/pron_indicconformer_gop.py` (IndicConformer-600m CTC GOP, mean). It uses the same flags and output format; see `baselines/README.md`. All three baselines run in one command: section 3.5.
- **PS scoring code:** `scoring/part4_score.py` and `scoring/appendix_a.py` implement the Part 4 measures, coverage rules and Appendix A bootstrap; see `scoring/README.md`.
- **Tests:** `pronunciation/.venv/bin/python -m pytest pronunciation/tests baselines/tests scoring/tests -q` (no models needed).
- **Freeze:** `pronunciation/freeze.txt` lists every checkpoint file of the frozen models with its SHA-256, the tokenizers, versions and commands; `python -m pronunciation.freeze --check` verifies a local copy.
- **How Option C was chosen (frozen 28 Nov 2026; Hindi default, Tamil `optionc`). P6 was chosen afterwards on Kathbath text-error tests (`pronunciation/appendixA/`, `docs/PART4_FINAL_METHODS.md`); it has not been run on the spoken-error set T2.** Research code: `experiments/pronunciation/`. On held-out dev data (FLEURS validation; errors written into the text, D1, or spoken by a TTS, D2) with rules fixed before any number was seen, then reported once on test data (FLEURS test + our own speakers, T1; MMS-TTS spoken errors, T2). One-error AUC = P(a correct clip scores above the same sentence with one error):
  - **Clip score:** the single worst sound beats the earlier worst-10% for every acoustic model: +0.13 to +0.22 on text-error test sets (e.g. Tamil MMS +0.207 [+0.186, +0.230]), and +0.054 [+0.016, +0.094] for Tamil MMS on spoken errors; never worse.
  - **Hindi model:** IndicConformer ≥ the earlier xnpx phoneme model on every Hindi test (spoken errors 0.589 vs 0.553; text errors 0.954 vs 0.884); the spoken-error gap is within noise.
  - **Tamil model:** MMS-1b ties IndicConformer at the old recipe (dev +0.001) and beats it on spoken errors at the new one (T2 0.619 vs 0.549, +0.070 [+0.017, +0.119]; post-hoc, and the T2 audio is MMS-TTS, the same family as the ear). IndicConformer stays better when the error is written into the text.
  - **Limits:** spoken single errors stay hard for every model (AUC 0.55–0.62); Hindi listener check: one native Hindi listener from the team rated 100 Hindi clips blind (1-5): Spearman with the shipped mean-GOP score +0.22 [+0.01, +0.41], with the single worst sound -0.04 [-0.24, +0.17], with the declared baseline +0.05 [-0.16, +0.26] (shipped - baseline +0.17 [+0.02, +0.33]); a sanity check, not a benchmark (one rater, Hindi only). Trade-off: the shipped Hindi mean GOP is a weaker single-error detector than the worst sound: one-error AUC 0.733 [0.715, 0.754] on text errors (worst sound 0.957, baseline 0.801) and 0.533 [0.511, 0.555] on spoken errors, below the baseline's 0.581 (-0.048 [-0.081, -0.016]); minimal pairs are handled by word ID, which is unchanged. The Tamil clip score has no listener ratings. The phoneme configuration stays available as an ablation: `--hindi-model phoneme --aggregate worst10`.
  - **Hindi clip score:** the shipped score is `ranker_rescaled` (above), meant to follow listeners' overall pronunciation ratings rather than to detect one wrong sound; the Hindi numbers in this list were measured with the single-worst-sound score (`--aggregate worst1`).

### 3.4 Optional directions: delivery and conversational naturalness

Both write their own CSV. The Part 4 output contract has no column for them, so they are never added to the Part 4 scores.

- **Delivery (`delivery/`)**: speaking pace (syllables per second of speech, pauses ≥ 0.25 s removed) and whether a sentence ends as a question (final pitch rise, Praat). Model-free. Validation on known-truth audio (time-scaled FLEURS, MMS-TTS at 5 rates, pitch-resynthesised questions): `experiments/delivery/`. Usage and results: `delivery/README.md`.
- **Conversational naturalness (`conversational/`)**: probability that a clip sounds conversational rather than read (MMS-1b alignment timing + WavLM-large features, small MLP, calibrated). Trained on IndicVoices Read vs Extempore (speaker-disjoint) and OmniVoice tone pairs. Unseen speakers: balanced accuracy 0.940 [0.928, 0.951] Hindi, 0.961 [0.952, 0.970] Tamil; OmniVoice test pairs ranked correctly 0.927 / 0.957; the unseen Indic Parler-TTS pairs are near chance, mostly because Parler barely changes its delivery. Usage, results and limits: `conversational/README.md`.

### 3.5 Baselines and `outputs.zip` (one command each)

**The released inputs -> one manifest.** Part 4 is scored on "the labeled clips of other teams in Hindi and Tamil", and
"pooled items never include your own contributions" (PS). `scoring/pool_manifests.py` reads the released Part 4 inputs (one
folder per team, `<team_id>/[part4/][inputs/]manifest.csv`; one team's set with `--team_id`; or a table with a `team_id`
column), leaves out `--own_team`, names every clip `team_id/clip_id` (the PS pooled ID, which `scoring/part4_score.py`
expects) and rewrites the audio paths relative to the new manifest. It never reads `answers/`, and keeps a clip whose
audio is missing (one output row per released clip; the scorers give it the neutral fallback) but lists it in the report.
The report also says whether our own team was in the release: check that the team ids it prints are spelled as expected.

```bash
.venv/bin/python -m scoring.pool_manifests --inputs <released>/part4 --own_team <our team id> \
    --out ../scratch/part4/manifest.csv --report ../scratch/part4/pool_report.json
```

The Part 4 baseline is one existing public evaluator per criterion, run on the same manifest and written in the same
output contract as the system (`clip_id,criterion,score,predicted_word`):

| Criterion | Baseline | Pinned checkpoint | Command inside the runner |
|---|---|---|---|
| Naturalness | UTMOS22 strong (SpeechMOS port, vendored in `third_party/speechmos`), scored on the waveform as loaded and clipped to [1, 5], with none of the system's trimming, guards or discontinuity penalty; replaced the first declared baseline, IndicMOS, with the judges' approval | `tarepan/SpeechMOS` release v1.0.0 `utmos22_strong_step7459_v1.pt`, SHA-256 `38aa51ab…9bff` (checked by the runner) | `naturalness.score --model utmos` |
| Speaker similarity | `microsoft/wavlm-base-plus-sv`, cosine of the x-vectors | `feb593a6` | `speaker_similarity.score --method wavlm_sv` |
| Pronunciation and `predicted_word` | IndicConformer-600m CTC GOP | `2a77d305`, tokenizers at IndicVoices `1d4c3cf3` | `baselines.pron_indicconformer_gop` |

```bash
# baselines only -> part4_baseline_scores.csv (+ per-criterion CSVs, run_info.json, logs/)
.venv/bin/python -m scoring.run_part4_baseline --input_manifest path/to/manifest.csv \
    --output_dir outputs/part4/baseline --seed <seed> --pron_python pronunciation/.venv/bin/python

# everything Part 4 puts in outputs.zip: the system (scoring.run_part4) and the baselines, then outputs.zip + outputs_hash.txt
.venv/bin/python -m scoring.make_part4_outputs --input_manifest path/to/manifest.csv --seed <seed> \
    --output_dir outputs/part4 --zip outputs/outputs.zip --pron_python pronunciation/.venv/bin/python \
    --code_commit <frozen commit>
```

**The code commit in `run_info.json`.** Both runners record the code commit under `"code"`. With `--code_commit <commit>`
(on `scoring.run_part4`, `scoring.run_part4_baseline` and `scoring.make_part4_outputs`, which passes it to both runners)
or, without the flag, the environment variable `P4_CODE_COMMIT`, that value is recorded with a note that it was given.
Otherwise the runners ask git (`git -C <Part 4 folder> rev-parse HEAD`), which also works when `part4/` sits inside the
team repository: the commit is then that repository's HEAD, and `tracked_files_modified` covers the Part 4 folder only.
Outside any git repository (a run from `code.zip`) the commit is `null`. **On release day, pass the frozen commit: the
commit named at the top of the team `freeze.txt`** (`--code_commit <that commit>`, or
`P4_CODE_COMMIT=<that commit> bash jobs/run_outputs.sh ...`, which passes the variable on as `--code_commit`). The
recorded commit is metadata only; it does not change any score.

`make_part4_outputs` writes `system/` and `baseline/` under `--output_dir`, validates both score CSVs with
`scoring/check_part4_output.py`, and zips them under `part4/` with sorted entries and fixed timestamps; stage logs and the
stages' own `*.run_info.json` (wall-clock times) stay out, so the same outputs give the same SHA-256. It refuses an
existing `system/` or `baseline/` folder unless `--overwrite`. Any released seed works (the child processes get
`PYTHONHASHSEED` = seed mod 2^32; `run_info.json` records the seed itself). If every scorable clip of a criterion and
language (at least 5) gets the neutral fallback score, a model did not load or run: the runner stops before combining
anything (`--allow_all_neutral` overrides), and `run_info.json` lists the neutral counts per criterion and language.
When other parts' outputs share the same `outputs.zip`,
leave out `--zip` and pack the whole outputs folder with `tools/package_endterm.py build --no_code_zip` (outputs.zip and
its hash only; the team's code.zip comes from `git archive`; `docs/END_TERM_RUNBOOK.md`).
Reference outputs of the system and the baselines on all 300 clips of `PART_FOUR_DATASET`, with how they were made:
`scoring/validation/`. Check a re-run against them with `python -m scoring.compare_scores --scores <csv> --reference <csv>`
(within 2% relative or 1e-4, `predicted_word` equal; Tamil P6 scores vary by about 1e-6 between runs).

---

## 4. Branch Layout

```text
naturalness/                 Naturalness scorers (score.py + runtime dependencies)
speaker_similarity/          CAM++ + ECAPA scorer (score.py, final.py, params.json, models/)
pronunciation/               GOP pronunciation scorer (score.py CLI, models.py, words.py, g2p_hi.py, tests/, validation/)
baselines/                   Declared IndicConformer GOP baseline + MMS round-trip baseline (all three baselines: scoring/run_part4_baseline.py)
delivery/                    Optional direction: pace and question-by-pitch tool (README, tests)
conversational/              Optional direction: conversational-naturalness metric (code, frozen weights, README)
experiments/                 Research code: pronunciation (Option C selection, bootstrap, validation) and delivery validation
scoring/                     PS Part 4 scoring code (Appendix A bootstrap, agreement, word ID, pairwise); run_part4.py (system),
                             run_part4_baseline.py (baselines), make_part4_outputs.py (both + outputs.zip),
                             compare_scores.py; validation/ (reference outputs)
models/                      Saved naturalness weights (naturalness_e52.npz, naturalness_e31_raw.npz, etc.)
third_party/speechmos/       Vendored UTMOS22 runtime
LICENSES/                    Boson Higgs Audio 2 and Meta Llama 3 agreements (section 6)
jobs/                        Linux: setup_envs.sh (both environments, --prefetch), run_outputs.sh (the outputs)
tools/prefetch_models.py     Download or --check every pinned checkpoint (revisions read from the scorers' code)
tools/heavy_lock.py          Machine-wide lock for heavy speech-model inference
requirements.txt             Core Python dependencies
README.md                    Usage guide
PART4_TECHNICAL_REPORT.md    Consolidated Part 4 technical paper & experimental report
docs/pronunciation/          Pronunciation story, score explainer, justification and limits, delivery explainer
```

## 5. Appendix A confidence intervals and data manifest

- **Pronunciation intervals (end-term Appendix A protocol).** `pronunciation/appendixA/p6_appendixA_ci.py` recomputes the
  Kathbath TEST intervals for the current scorer, P6 (Tamil) and Option C (Hindi) with the repo's own Appendix A draws
  (`naturalness.common.bootstrap_draws` and `ci_from_replicates`: SHA-256 of `seed|selection|item_id`, 1,000 replicates,
  endpoints at zero-based positions 24 and 974; seed 0, one selection string per resampled population). The unit is a
  Kathbath clip id (clip measures) or a word-ID item id (word identification). It reads only the stored scores under
  `pronunciation/appendixA/` (no model, no audio) and stops if a point estimate does not match the published one:

  ```powershell
  cd pronunciation/appendixA
  ..\..\.venv\Scripts\python.exe p6_appendixA_ci.py
  ```

  It writes `results/p6_appendixA_ci.csv` and `results/p6_appendixA_paired.csv`. Re-running it reproduces both files
  byte for byte. `results/appendixA_audit.md` lists which other Part 4 intervals do not yet follow Appendix A.
- **Data manifest.** `data_manifest.csv` lists every data source used, its licence, revision and the hours used. Rows
  whose hours or revision could not be measured say so in the row.

## 6. Licences of what this folder ships

- **Trained weights in this folder** (`models/naturalness_*.npz`, `speaker_similarity/models/`, `conversational/models/`):
  heads, cohorts and calibrations fitted on features of `facebook/mms-300m`, `facebook/mms-1b-all` (both CC-BY-NC-4.0),
  WeSpeaker CAM++ and SpeechBrain ECAPA (Apache-2.0); released for non-commercial use under CC-BY-NC-4.0, the licence of
  the MMS features. Their training data and its licences: `data_manifest.csv`.
- **`conversational/models/metric_conversational.joblib`** is also trained on OmniVoice-generated speech, and OmniVoice
  codes audio with Boson AI's Higgs Audio 2 tokenizer. As the Boson Higgs Audio 2 Community License asks, it is released
  as **Higgs Audio 2 Conversational Naturalness Metric** (the file name is unchanged), with copies of that licence and of
  the Meta Llama 3 Community License it is based on in `LICENSES/`, and this notice: Built with Higgs Materials licensed
  from Boson AI USA, Inc., Copyright Boson AI USA, Inc., All Rights Reserved and Meta Llama 3 licensed under the Meta
  Llama 3 Community License, Copyright Meta Platforms, Inc., All Rights Reserved. Meta Llama 3 is licensed under the Meta
  Llama 3 Community License, Copyright (c) Meta Platforms, Inc. All Rights Reserved.
- **`third_party/speechmos/`**: the UTMOS22 runtime of tarepan/SpeechMOS, MIT (`third_party/speechmos/LICENSE`); its
  `speechmos/utmos22/fairseq_alt.py` is adapted from fairseq, MIT License, Copyright (c) Facebook, Inc. and its
  affiliates.
- **Public checkpoints** are downloaded at pinned revisions and not redistributed (section 1.5; the gated IndicConformer
  and its tokenizers included).
