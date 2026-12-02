# Data from Almost Nothing — Part 1 pipeline

This repository turns the spontaneous, mostly untranscribed speech of the Vaani dataset into clean, aligned
text–audio pairs for training a voice, for the four Part 1 languages: **Bhojpuri, Chhattisgarhi, Magahi and Maithili**.
It uses no speech in these languages other than the Vaani pool at the pinned revision, and only public checkpoints
released before the problem statement.

Every clip of the pool goes through the stages below, in this order (one module per stage under `src/`;
`src/run_language.sh` runs them in sequence). Stages 1–4 compute and store results for every clip; stage 5
then applies a chain of filters, each chosen by measurement on the human-transcribed clips, which decides which clips
are kept and which text they carry.

1. **Audio extraction and amplitude normalisation** (`audio.py`, runs first, before any model) — each clip's WAV is
   extracted from the Vaani parquet unchanged; this original is what the manifests reference and ship. An
   amplitude-normalised copy is then made from it: mono, 16 kHz, peak-normalised to −3 dBFS with at most 4× gain. On
   this copy the stage records whether more than 1 % of the input samples are clipped or the peak is still below
   −25 dBFS after the gain (no copy is kept for such clips), and measures the seconds of active speech (25 ms frames
   within 35 dB of the loudest).
2. **ASR on every clip, once** (`asr.py`) — run on the amplitude-normalised copy from stage 1 (on the original audio
   only for clips without a copy). [indic-transcribe-core](https://huggingface.co/bodhan-ai/indic-transcribe-core)
   (Bhojpuri `bho`, Maithili `mai`), [indic-transcribe-flex](https://huggingface.co/bodhan-ai/indic-transcribe-flex)
   (Chhattisgarhi `hne`), [SraVaani-1.0](https://huggingface.co/ARTPARK-IISc/SraVaani-1.0) (Magahi). Canary models decode with 10 beams and keep the candidate with the
   highest log-probability; SraVaani decodes greedily. Confidence = mean log-probability per generated token.
3. **Language ID** (`lid.py`) — Vaani-LID_v0, zero-shot, on the same amplitude-normalised copy; it gives each clip a
   Hindi score P(Hindi) / (P(Hindi) + P(target)).
4. **Correction** (`correction.py`) — for a seeded random half of the pool, the ASR text is rewritten by learned spelling
   rules plus a ByT5-small corrector whose output is kept only if it changes at most τ of the characters.
5. **Manifest** (`manifest.py`) — the filters, applied in this order to the stored results of stages 1–4:
   1. **Hindi filter** — a clip is dropped if its Hindi score from stage 3 is > 0.5.
   2. **Amplitude check** — clips flagged in stage 1 (more than 1 % clipped samples, or still quieter than −25 dBFS
      after the gain) are dropped.
   3. **2 s gate** — clips with at most 2 s of active speech (measured in stage 1) are dropped.
   4. **Text** — the human transcript where Vaani has a usable one (annotated English words in Latin script); clips
      whose human transcript is unusable are dropped; otherwise the ASR text (corrected in stage 4 for the drawn half).
   5. **Confidence** — ASR-text clips need a mean token log-probability at or above the language's threshold, set
      where it removes about 10 % of the pool (each ASR model has its own scale).
   6. **Repeated audio** — an audio file that appears under two Vaani identifiers is kept once.
6. **English words in Latin script** (`romanize.py`) — English words that the ASR wrote in Devanagari are written in
   Latin script with a word lexicon labelled by [Gemma-4-31B-it](https://huggingface.co/google/gemma-4-31B-it) in two passes (shipped in `weights/romanization/`).
7. **Packaging** (`package.py`) — anonymous identifiers (`clip_` + the first 20 hex digits of the audio SHA-256),
   relative audio paths, and the PS 7-step baseline manifest. **No audio is distributed:** `src.post_asr.fetch_audio`
   rebuilds each manifest's `audio/` folder from the Vaani pool itself, matching clips by their SHA-256.

## Results

| | Bhojpuri | Chhattisgarhi | Magahi | Maithili |
|---|---:|---:|---:|---:|
| Vaani pool (clips / hours) | 287,492 / 489.9 | 275,580 / 406.5 | 69,288 / 110.9 | 259,081 / 465.5 |
| **`pipeline_manifest.csv`** (pairs / hours) | **202,497 / 374.3** | **200,552 / 336.5** | **40,818 / 71.1** | **183,190 / 353.8** |
| `baseline_pipeline_manifest.csv` (pairs / hours) | 14,249 / 24.2 | 11,363 / 16.8 | 3,132 / 5.4 | 10,031 / 18.4 |
| Audio vs. the baseline recipe | 15× | 20× | 13× | 19× |
| Confidence threshold (mean token log-prob) | −0.28 | −0.382 | −0.382 | −0.215 |
| Corrector, held-out test light WER (ASR → corrected) | 0.341 → 0.301 | 0.453 → 0.388 | 0.284 → 0.273 | 0.479 → 0.283 |
| Romanization, CER vs. human text (before → after), in-pool * | 0.217 → 0.139 | 0.279 → 0.213 | 0.251 → 0.162 | 0.283 → 0.204 |
| Romanization, English words recall / precision, in-pool * | 0.78 / 0.75 | 0.76 / 0.75 | 0.76 / 0.78 | 0.65 / 0.75 |

The corrector row is the **light WER**: both texts are normalised with `normalize.norm_light` (Unicode NFC, tags
removed, zero-width characters removed, punctuation and danda removed, Devanagari digits unified, whitespace
collapsed) before scoring. This is **not** the PS normalisation: light normalisation does not lowercase, and it also
strips tags and unifies digits. The romanization rows use the PS normalisation (Unicode NFC → lowercase →
punctuation removed → whitespace collapsed). The pair and hour counts can be recounted from the
manifests in `manifests/`; the thresholds are in `include/config.py`; the corrector numbers are in
`weights/byt5_<language>/artifacts/report.md`. The measurement files of the runs behind the delivered manifests are in
`results/<language>/` (waterfall, summary, confidence curve, romanization evaluation, corpus statistics); the Bhojpuri
filter study (per-filter waterfall, confidence curve, third-language CER) is in `experiments/03_filter_analyses/`. No human listening test has been run on these final pairs.

\* **In-pool measure.** The romanization rows are measured on the manifest's clips that have a human transcript.
The lexicon was labelled from the words and example lines of this same manifest (those clips included) and of
those clips' ASR text, so the rows describe this pool. They are not an estimate for new speakers or for words
outside the lexicon.

## Code tree

```
.
├── README.md                     # This file.
├── requirements.txt              # The pinned packages of the pipeline.
├── requirements-vllm.txt         # A separate environment, only to serve Gemma when re-labelling romanization.
├── data_manifest.csv             # Data provenance (PS rule): every source, its licence, revision and hours used.
├── manifests/<language>/         # THE DELIVERABLES, per language (sorted by pair_id):
│   ├── pipeline_manifest.csv         #   pair_id, transcript, audio_path, audio_sha256
│   ├── pipeline_manifest_full.csv    #   + transcript_before_romanization, gender, district
│   └── baseline_pipeline_manifest.csv#   the PS 7-step baseline recipe
│                                     #   (audio/clip_<id>.wav is NOT included: rebuild it with src.post_asr.fetch_audio)
├── weights/
│   ├── byt5_<language>/          # The trained post-ASR correctors (byt5_best/) and their spelling rules,
│   │                             # change cap and selection (artifacts/).
│   └── romanization/             # <language>_lexicon.tsv: the Gemma-labelled English-word lexicons.
├── src/                          # The pipeline, one module per stage, grouped by position relative to ASR.
│   ├── run_language.sh           # The orchestrator: every stage of one language, in order, on one machine.
│   ├── pre_asr/                  # Before ASR: audio extraction, amplitude-normalised copy, active speech.
│   ├── asr/                      # ASR: Canary / SraVaani decoding.
│   └── post_asr/                 # After ASR: language ID, ByT5 correction, manifest filters, threshold report,
│       │                         # romanization, packaging, audio rebuild, Appendix A sampling.
│       └── byt5_training/        # Spelling rules + ByT5 corrector training for a language.
├── include/                      # Shared code imported by every stage: settings, file I/O, normalisation, cleaning.
├── scripts/                         # One shell script per stage (bash; slice J of NJ), the merges, env.sh, setup_env.sh.
├── tools/                        # Downloads (models, Vaani), data_manifest.csv, corpus statistics,
│                                 # the confidence-curve plot, the vLLM launcher used for Gemma.
├── tests/                        # CPU-only unit tests: python -m tests.test_core
├── results/<language>/           # The measurements of the runs behind the delivered manifests (waterfall, summary,
│                                 # confidence curve, romanization evaluation, corpus statistics, GPU hours).
├── freeze.txt                    # Frozen hashes, commands and seeds of Part 1 (its section of ../freeze.txt).
└── experiments/                  # Everything tried on the way, indexed in experiments/README.md.
```

Every command below is run **from the Part 1 folder** (`part1/`, the folder holding this README): Python stages as
`python -m src.<stage>.<module>`, shell scripts as `bash scripts/<script>.sh` and `bash src/run_language.sh`.
(The code was restructured on 2026-11-30 from `scripts/{part1,jobs,byt5_training,analysis,download,tools}` and
`tests/` into this layout; behaviour is unchanged.)

## What each file implements

| File | What it does |
|---|---|
| `src/run_language.sh` | **Orchestrator**: runs stages 1–7 of one language in order on one machine (see "The whole language in one command"). |
| `src/pre_asr/audio.py` | Stage 1: extracts each clip's WAV from the Vaani parquet (unchanged bytes), makes the amplitude-normalised copy, active-speech seconds. |
| `src/asr/asr.py` | Stage 2: Canary 10-beam decoding with candidate scoring; SraVaani greedy decoding with per-token log-probabilities. |
| `src/post_asr/lid.py` | Stage 3: Vaani-LID_v0 language probabilities and the Hindi score. |
| `src/post_asr/correction.py` | Stage 4: the seeded random half, spelling rules + ByT5 with the change cap; resumable across GPU re-splits. |
| `src/post_asr/manifest.py` | Stage 5: the filters in order, text choice, repeated audio, the PS baseline recipe, the waterfall. |
| `src/post_asr/romanize.py`, `prompts.py` | Stage 6: vocabulary, the two Gemma labelling passes, the lexicon, replacement, evaluation. |
| `src/post_asr/package.py` | Stage 7: anonymous identifiers, audio placement (hard link or copy), the delivered CSVs, checks. |
| `src/post_asr/fetch_audio.py` | Rebuilds a language's `audio/` folder from the pinned Vaani pool by SHA-256 (the audio is not distributed). |
| `src/post_asr/sample_pairs.py` | The PS's Appendix A: the seeded selection of the 200 pairs per manifest for the listeners, and the bootstrap interval of precision. |
| `src/post_asr/pack_outputs.py` | Part 1's share of `outputs.zip`: the two samples plus their WAVs (hash-checked) in `outputs/part1/`. |
| `src/post_asr/report.py` | The confidence-vs-CER curve and third-language CER used to set a language's threshold. |
| `src/post_asr/byt5_training/` | `make_data.py` (speaker-disjoint split), `pipeline.py` (spelling rules, evaluation, change cap), `train_byt5.py`, `select_best.py` (from byt5-small vs. from the Bhojpuri corrector, chosen on dev). |
| `include/config.py` | **Every setting** — locations (from environment variables), model revisions, thresholds, per-language choices. |
| `include/text.py`, `normalize.py` | Transcript cleaning (pipeline and PS baseline recipe); Devanagari normalisation. |
| `include/fileio.py` | CSV/JSON helpers, SHA-256, resumable journals. |
| `scripts/*.sh` | One script per stage (`01_audio.sh` … `05_romanize.sh`), `merge.sh`, `run_romanize.sh`, `train_byt5.sh`, `env.sh` (sourced by all), `setup_env.sh` (builds the environment, see "Installation"). |
| `tools/download.py` | Fetches the public models, Gemma and the Vaani pool at pinned revisions. |
| `tools/data_manifest.py` | Writes `data_manifest.csv` from the result files and the pinned revisions in `include/config.py`. |
| `tools/corpus_stats.py` | States, districts, gender, speakers, prompt type: original pool vs. manifest. |
| `tools/plot_confidence_curve.py` | The confidence plot with the chosen threshold marked. |
| `tools/serve_gemma.py` | Starts the vLLM OpenAI-compatible server for Gemma (romanization labelling). |
| `tests/test_core.py` | CPU-only unit tests (see "Unit tests"). |

## Requirements

- **Python 3.13** (exactly; every stage script stops in `scripts/env.sh` on any other version) with the packages in
  `requirements.txt` (PyTorch 2.11.0, CUDA 12.8 build).
- GPUs for stages 2–4 (any CUDA GPU; numbers here come from A100-80GB). Stages 1, 5, 7 and the analysis run on CPU.
- Only to **re-label** romanization: a second environment with `requirements-vllm.txt` (vLLM 0.23) and enough GPU
  memory for Gemma-4-31B-it in bf16 (one 80 GB GPU per server). Applying the shipped lexicons needs no GPU.
- The two requirements files pin **different `transformers` versions on purpose**: `requirements.txt` has 5.16.1 (the
  pipeline), `requirements-vllm.txt` has 5.12.0 (the vLLM server that serves Gemma). They are two separate virtual
  environments and must never be installed together; the pipeline reaches the server over HTTP only. Each file
  still pins its own version with `==`.

## Installation

**Linux, one command (from this folder):** `bash scripts/setup_env.sh` builds `.venv` from the pinned files (Python 3.13;
torch/torchaudio from the CUDA 12.8 index, or `TORCH_INDEX=https://download.pytorch.org/whl/cpu` on a CPU-only machine), runs
the unit tests in it, and writes `env_local.sh`; `export P1_ENV_SETUP=$PWD/env_local.sh` then makes every stage script use
that environment. `--vllm` adds the separate Gemma-server environment (re-labelling only) and `--models` downloads the
pinned public checkpoints (`tools/download.py models`; log in to Hugging Face first for the gated ones). The same steps by
hand:

```bash
python -m venv .venv && source .venv/bin/activate
# Install the CUDA 12.8 build of PyTorch 2.11.0 first (it is not the default PyPI build):
pip install torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu128
# then the rest:
pip install -r requirements.txt
```

## Models and data

Accept the terms of the gated repositories `ARTPARK-IISc/Vaani`, `bodhan-ai/indic-transcribe-core`,
`bodhan-ai/indic-transcribe-flex` and `ARTPARK-IISc/SraVaani-1.0` on Hugging Face (Gemma is not gated), log in with
`hf auth login`, then from the repository root:

```bash
python tools/download.py models                                     # -> models/ (or $P1_MODELS_DIR)
python tools/download.py vaani Bhojpuri Chhattisgarhi Magahi Maithili   # -> data/vaani/ (or $P1_VAANI_DIR)
python tools/download.py gemma                                      # optional: re-labelling only
```

| Model | Revision | Hugging Face (at the pinned revision) | Licence | Used for |
|---|---|---|---|---|
| bodhan-ai/indic-transcribe-core | e083ab7d |https://huggingface.co/bodhan-ai/indic-transcribe-core/tree/e083ab7dfeeddcb5c0b4a2d7df53f53e7b0f1537 | Indic Open Model License v1.0 (Bodhan AI) | ASR: Bhojpuri, Maithili |
| bodhan-ai/indic-transcribe-flex | ecba9bac | https://huggingface.co/bodhan-ai/indic-transcribe-flex/tree/ecba9bac9013c0340fe814b336897ee51ed80be9 | Indic Open Model License v1.0 (Bodhan AI) | ASR: Chhattisgarhi |
| ARTPARK-IISc/SraVaani-1.0 | f5dd5358 | https://huggingface.co/ARTPARK-IISc/SraVaani-1.0/tree/f5dd5358325a5208775b91dad98918e079ea2b27 | MIT | ASR: Magahi |
| ARTPARK-IISc/Vaani-LID_v0 | df5a1394 | https://huggingface.co/ARTPARK-IISc/Vaani-LID_v0/tree/df5a1394996671df3234ee23257d3259a40058fd | MIT | Hindi filter |
| openai/whisper-large-v3-turbo (config only) | 41f01f3f | https://huggingface.co/openai/whisper-large-v3-turbo/tree/41f01f3fe87f28c78e2fbf8b568835947dd65ed9 | MIT | builds Vaani-LID's encoder |
| google/byt5-small | 68377bdc | https://huggingface.co/google/byt5-small/tree/68377bdc18a2ffec8a0533fef03b1c513a4dd49d | Apache-2.0 | base of the correctors |
| google/gemma-4-31B-it | 35487898 | https://huggingface.co/google/gemma-4-31B-it/tree/3548789868c5356dbf307c98e6f609007b82b3eb | Apache-2.0 | romanization labels (text only) |
| **Data:** ARTPARK-IISc/Vaani `audio/<Language>` | 9e6ed4f9 (pinned by the PS) | https://huggingface.co/datasets/ARTPARK-IISc/Vaani/tree/9e6ed4f94f7060e633cbc500480623ae7521522c | CC-BY-4.0 | the only speech used |

**Licences and attribution.** Built with indic-transcribe-core from Bodhan AI / AI4Bharat. Built with
indic-transcribe-flex from Bodhan AI / AI4Bharat. The trained ByT5 correctors are Derivatives of those models under the
Indic Open Model License v1.0 (their training inputs are its transcriptions) and are made available under it
(`LICENSES/INDIC_OPEN_MODEL_LICENSE-1.0.md`; base google/byt5-small: `LICENSES/Apache-2.0.txt`); see `weights/README.md`
and `data_manifest.csv`. The manifests carry Vaani transcripts and metadata (CC-BY-4.0; attribution above).

Each revision was checked against the Hugging Face API on 2026-12-01 and matches `include/config.py`. SraVaani-1.0 and
Gemma-4-31B-it have newer commits on `main` since; the pipeline uses the pinned ones above, not `main`.

## Configuration

All locations come from environment variables (defaults inside this folder):

| Variable | Default | Meaning |
|---|---|---|
| `P1_VAANI_DIR` | `data/vaani` | the Vaani snapshot (`audio/<Language>/*.parquet`) |
| `P1_MODELS_DIR` | `models` | one folder per public model |
| `P1_WORK_DIR` | `work` | stage outputs, one folder per language |
| `P1_LOG_DIR` | `work/logs` | job logs |
| `P1_AUDIO_DIR` | `manifests/<language>/audio` | where packaging and `fetch_audio` write the WAVs (one folder per language) |
| `P1_GEMMA_DIR` | `models/gemma-4-31b-it` | Gemma, for re-labelling |
| `P1_VLLM_PYTHON` | `python` | the interpreter of the vLLM environment |
| `P1_ENV_SETUP` | — | optional file sourced by every stage script (module loads, environment activation, the variables above) |

Every threshold and per-language choice is a constant in `include/config.py`; stages take it as the default of
their command-line option.

## Quick start: the manifests of one language

From the repository root, with the environment active. Each stage writes into `$P1_WORK_DIR/<language>/` and resumes if
restarted; `--k K --n N` runs slice K of N, then `--merge` joins the slices.

```bash
L=Magahi
python -m src.pre_asr.audio    --language $L --k 0 --n 1 && python -m src.pre_asr.audio --language $L --merge   # CPU
python -m src.asr.asr      --language $L --k 0 --n 1 && python -m src.asr.asr   --language $L --merge   # GPU
python -m src.post_asr.lid      --language $L --k 0 --n 1 && python -m src.post_asr.lid   --language $L --merge   # GPU
python -m src.post_asr.correction --language $L --draw
python -m src.post_asr.correction --language $L --k 0 --n 1 && python -m src.post_asr.correction --language $L --merge   # GPU
python -m src.post_asr.report   --language $L          # confidence curve (for choosing the threshold)
python -m src.post_asr.manifest --language $L          # threshold from config.py
python -m src.post_asr.romanize --language $L --prepare && python -m src.post_asr.romanize --language $L --final
                                                # --final applies the shipped weights/romanization/<language>_lexicon.tsv;
                                                # after a local --label run it uses that run's pass-1 + pass-2 labels instead
                                                # (written to <work>/romanize/lexicon.tsv; the shipped file is never changed)
python -m src.post_asr.package  --language $L          # -> manifests/<language>/
python -m tools.corpus_stats --language $L   # original pool vs. manifest statistics
```

The report, manifest, romanization, packaging and `corpus_stats` steps also write their measurements (waterfall,
confidence curve, romanization evaluation, corpus statistics) to `results/<language>/`; the shipped `results/` holds
those of the runs behind the delivered manifests.

To re-label romanization instead of applying the shipped lexicon, run `--label 1` (on a Gemma server), `--targets`,
`--label 2` and `--final` (see `scripts/05_romanize.sh`).

### The whole language in one command

From the repository root, with the environment active:

```bash
bash src/run_language.sh <Language>
```

For example, to reproduce the Bhojpuri manifests:

```bash
bash src/run_language.sh Bhojpuri
```

It runs every stage in order on one machine, using every visible GPU (`CUDA_VISIBLE_DEVICES`; when it is unset,
every GPU that `nvidia-smi` lists, exported so that all stages use the same ones):

```
audio → ASR → language ID → draw → corrector training (only if weights/byt5_<language>/ is missing)
      → ByT5 correction → report → manifest → romanization → packaging
```

- **The only argument is the language** (`Bhojpuri`, `Chhattisgarhi`, `Magahi` or `Maithili`). There is no threshold
  argument: the manifest is built at the confidence threshold stored in `include/config.py`
  (`LANGUAGES[<language>]['conf']`):

  | Language | Bhojpuri | Chhattisgarhi | Magahi | Maithili |
  |---|---:|---:|---:|---:|
  | Threshold (mean token log-prob) | −0.28 | −0.382 | −0.382 | −0.215 |

- For a new language whose threshold is still `None`, the run stops after the report. Read the confidence plot it
  writes (`confidence_by_quantile.png`), set the threshold in `include/config.py`, and run the same command again;
  every stage resumes, so work already done is skipped.
- Logs go to `$P1_LOG_DIR/<language>/` (default `work/logs/<language>/`); the delivered files to
  `manifests/<language>/`.
- Romanization applies the shipped lexicon (`scripts/run_romanize.sh`); to re-label with Gemma instead, run
  `RELABEL=1 bash scripts/run_romanize.sh <Language>` after the manifest stage.

To spread the work over several machines, run a stage's script once per slice (`J=0..NJ-1`; each script's header
gives the resources of one slice), then that stage's merge (`scripts/merge.sh`), in the same order.

#### Exit codes and error messages

Every entry point (`src/run_language.sh`, the `scripts/*.sh` scripts and each `python -m src....` module) ends with one
of three exit codes:

| Code | Meaning | Examples of the message |
|---:|---|---|
| 0 | Finished. Also used when a new language stops before the manifest because its threshold is `None` (see above). | `== Bhojpuri: done` |
| 1 | A stage could not run or did not finish. The message names the missing file or folder and the step that writes it. | `missing input: work/bhojpuri/audio.csv`, `ASR incomplete: 3 clips missing ...; resubmit the workers`, `no *.parquet shards in data/vaani/audio/Bhojpuri` |
| 2 | Wrong usage: missing or unknown argument, unknown language, unset `PLANG`/`J`/`NJ`/`STAGE`/`PASS`, or `--k` not below `--n`. | `usage: bash src/run_language.sh <Language>`, `FAIL: unknown language 'Foo'; expected one of: ...` |

Inputs are checked before any model is loaded, so a missing input stops a stage within seconds. `src/run_language.sh`
stops at the first failing stage with that stage's exit code and prints
`FAILED (exit <code>): <Language> at step "<stage>"; see the logs in <log folder>`. The multi-worker scripts
(`scripts/02_asr.sh`, `scripts/04_post_asr.sh`, `scripts/05_romanize.sh`) exit 1 if any worker fails and name its log files.
Rerunning the same command after fixing the cause resumes where the run stopped.

### Training the corrector for a new language

`scripts/train_byt5.sh` (1 GPU, 1–2 h): a speaker-disjoint split (64/19/17 %, seed 42) of the language's
human-transcribed clips, the spelling rules, ByT5 trained twice (from byt5-small and from the Bhojpuri corrector; at
most 8 epochs, batch 8, learning rate 3e-4, early stopping on dev loss), the change cap chosen on dev for each, and the
run with the lower dev WER installed as `weights/byt5_<language>/`.

## The delivered manifests

```
pair_id,transcript,audio_path,audio_sha256
clip_000112087d5456ab2c7c,अंदर के माहौल ऐसने रहे पूरा बहुत सारा table और जे वला cash counter अलग पर्ची अलग ।,audio/clip_000112087d5456ab2c7c.wav,000112087d5456ab2c7c7d58729edf29743bc5e2f2a633cccd78910391bb4777
```

- `pair_id` is derived from the audio alone, so it is stable and carries no speaker or place name.
- `audio_path` is relative to the language folder; the WAV is the clip exactly as stored in Vaani (`audio_sha256` is
  its hash). The audio is not part of this repository; recreate it from Vaani with

  ```bash
  python tools/download.py vaani Maithili              # the pinned pool (from the repository root)
  python -m src.post_asr.fetch_audio --language Maithili         # -> manifests/maithili/audio/, every file checked by hash
  ```
- Native words are in Devanagari, English words in Latin script.
- `baseline_pipeline_manifest.csv` follows the PS's seven-step transcript-cleaning recipe on the clips with a usable
  human transcript; a clip in both manifests has the same `pair_id` and audio file. Each deleted tag, `{...}`
  annotation and `--` leaves a space before whitespace is collapsed, so the words on either side never merge. On
  Bhojpuri this differs from deleting them outright in 16 of the 14,249 transcripts, all in spacing only (for
  example `छोटे{छोटा}-छोटे{छोटा}` gives `छोटे -छोटे`, not `छोटे-छोटे`); in one of them, deleting outright would have
  joined two words. The words themselves are the same either way.

### Sampling the pairs for the precision check (after the seed is released)

The PS's Appendix A, with no random-number library: each pair's key is SHA-256 of `seed|part1_pipeline_pairs|pair_id`
(or `part1_baseline_pairs` for the baseline manifest), pairs are sorted by key, and the first 200 are taken.

```bash
python -m src.post_asr.sample_pairs --language Maithili --seed <published seed>
# -> work/maithili/outputs/sampled_pipeline_pairs.csv and sampled_baseline_pairs.csv
```

For `outputs.zip`, `pack_outputs` runs the same sampling and copies the sampled clips' audio next to the CSVs:

```bash
python -m src.post_asr.fetch_audio  --language Maithili                           # the audio, once (see above)
python -m src.post_asr.pack_outputs --language Maithili --seed <published seed>
# -> ../outputs/part1/sampled_pipeline_pairs.csv, sampled_baseline_pairs.csv and audio/clip_<id>.wav
```

Each WAV is checked against its `audio_sha256`; the CSVs' `audio_path` (`audio/clip_<id>.wav`) resolves inside
`outputs/part1/`, and a clip in both samples is copied once. It refuses a folder that already holds these files unless
`--overwrite`. The combined `outputs.zip` of all parts is built from `outputs/` with `part4/tools/package_endterm.py build`.

`src.post_asr.sample_pairs.precision_ci(seed, 'precision_pipeline', scores)` gives precision and its bootstrap interval
(1,000 replicates, draws from SHA-256 of `seed|bootstrap|measure|r|j`) from the listeners' pair scores.

### The voice outputs: 30 held-out sentences, system and voice-gain baseline (after the seed is released)

The released seed picks, with Appendix A, 30 of the pooled held-out sentences of every team in the language
(`part1_sentences`) and one pooled Part 2 speaker of a team that does not work in it (`part1_speaker`). The voice is
Part 2's system trained on `pipeline_manifest_full.csv`; the voice-gain baseline is Part 2's `voice_gain_baseline`,
trained on `baseline_pipeline_manifest.csv`. Both are Part 2's frozen inference, so the commands (selection with
`part2/scripts/prepare_part1_voice.sh`, inference with both systems, `check_outputs.sh`) are in `../part2/README.md`,
"Part 1 voice outputs", and in `freeze.txt`.

## Unit tests

```bash
python -m tests.test_core          # from the repository root; CPU, seconds; prints ALL PASS
```

They cover the transcript cleaning and the PS recipe, the amplitude check and the 2 s gate, the Hindi score, the
order and meaning of the filters, the change cap, the romanization prompts, parsing, replacement and scoring, the
packaging (anonymous identifiers, relative paths, hashes, refusal of repeated audio), the corpus statistics, the
resumable journals, the pinned revisions, the configuration, and the Appendix A selection and bootstrap (checked
against the rule written out independently, and on the shipped Magahi manifests). They also run under pytest.

## Weight files and their SHA-256

The trained ByT5 correctors and the romanization lexicons (computed 2026-11-30 from the files in `weights/`). Check a copy with
`sha256sum -c` against these values, or `sha256sum weights/byt5_*/byt5_best/* weights/romanization/*.tsv`.

**Download.** Every file of `weights/` is in the repository except the four `model.safetensors` (1.2 GB each). They are
stored in S3 at a fixed object version, `s3://rime-weights/part1/weights/byt5_<language>/byt5_best/model.safetensors`
(public link: https://rime-weights.s3.ap-south-1.amazonaws.com/part1/weights/byt5_<language>/byt5_best/model.safetensors), and listed
with their size and SHA-256 in the top-level `large_files.tsv`. From the repository root, `python fetch_large_files.py`
downloads them into `part1/weights/` and checks every hash (`--check` verifies only). The full `weights/` folder,
small files included, is mirrored under `s3://rime-weights/part1/weights/`.

| File | SHA-256 |
|---|---|
| `weights/byt5_bhojpuri/byt5_best/model.safetensors` | `b24b1dfbf743c9b084aba6050a01732f4fe7232572be0288b38538796476a0b2` |
| `weights/byt5_chhattisgarhi/byt5_best/model.safetensors` | `a3234350ed20932f283700e65739ec01d1419eb5739d8a99d0513ec6c857e862` |
| `weights/byt5_magahi/byt5_best/model.safetensors` | `35fbcd03b472544f42840380677eace3348bf0e903f97912e105917747c47d52` |
| `weights/byt5_maithili/byt5_best/model.safetensors` | `f4d8eac2632536d7aac9a43fcc6d67c09e932bb5072958279ad2940d692ad8a4` |
| `weights/byt5_<language>/byt5_best/config.json` (identical for all four) | `59127d952ea9084ce676d31091967c280eaf293a6ab3fa7e7c5d41e5c87f3f44` |
| `weights/byt5_<language>/byt5_best/generation_config.json` (identical for all four) | `ba2dc677a862810c94e6a1a7d788082080f3014ee55443e157d9452b9f1af96c` |
| `weights/romanization/bhojpuri_lexicon.tsv` | `f94f22efae3b0613cbf1aa60dd3cf2fc0dc77b83503541d59f73b03f549d75a0` |
| `weights/romanization/chhattisgarhi_lexicon.tsv` | `ba97f8f11959ddb008b4dcc9761217d35516473464cdff6628745e2aee3305ca` |
| `weights/romanization/magahi_lexicon.tsv` | `bb28f397d2980dc26f487e4af9d594eb09699c637de1b52fe0b4d8d554ba9254` |
| `weights/romanization/maithili_lexicon.tsv` | `16b203bc0901316aa2676f4059ca57e26f52375ddc2818d96acfd9c239ea02f4` |

The same hashes are in `freeze.txt`, which also records the public checkpoints, the Part 2 voices, the commands and the seeds.


## Data rules followed

- The Vaani pool at revision `9e6ed4f9` is the only speech in the Part 1 languages; no other recordings and no
  synthetic speech in these languages are used.
- All models are public checkpoints released before the problem statement; all model-generated text (romanization
  labels) comes from an open model.
- The trained weights in `weights/` are learned from the Vaani pool's own human transcripts.
