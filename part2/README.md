# Higgs Audio 2 Cross-Lingual Voice Cloning — Part 2 (My voice, my languages)

Given a short enrollment clip of a person (at most 30 s, in Hindi, Tamil or English), this system
speaks any target text in **Hindi, Tamil, Indian English or Bhojpuri** (the Part 1 language) in that person's voice.
Input: enrollment clip + enrollment language + target text (synthesised exactly as given: no Part 3 frontend, no
normalisation) + target language (`hi` / `ta` / `en` / `bho`). There is no transcript input and no gender input: the
system transcribes the enrollment itself. Output: one 24 kHz, 16-bit mono WAV per input.

## The final pipeline

| Step | Module | What it does |
|---:|---|---|
| 0 | `src/inference/denoise.py` | **Denoise the enrollment**: DeepFilterNet 3 (deepfilternet 0.5.6), full suppression (`atten_lim_db=None`), resampled to the model rate and back, same length, PCM16 at the input rate. Own environment (Python 3.10), run as a subprocess. |
| 1 | `src/inference/loudness/` | **Loudness stage** on the denoised enrollment: phrase stage (phrases above the file's median momentary loudness capped at it), event stage (50 ms events capped at median + 7 dB), make-up gain to at least the ORIGINAL enrollment's integrated loudness + look-ahead limiter at 0.9. |
| 2 | `src/inference/donor.py` | **Donor retrieval** from the donor bank: ECAPA embedding of the processed enrollment, centred by the enrollment language's bank mean; the nearest bank speaker of the target language over both genders (no gender input), below the same-person guard. All of the donor's clips are converted. |
| 3 | `src/inference/convert.py` | **Voice conversion** of the donor's clips into the enrollee's voice with our trained Seed-VC (whisper-small content encoder, fp16, 30 diffusion steps, CFG 0.7; reference = processed enrollment). Own environment (transformers 4.46), run as a subprocess. |
| 4 | `src/inference/transcript.py`, `prompt.py` | **Enrollment transcript**: the processed enrollment transcribed by indic-transcribe-flex (hi, ta; 10 beams, native script) or whisper-large-v3 (en), cached per enrollment. **Joined prompt** = enrollment part (≤ 7.5 s) + 0.3 s + converted-donor part (≤ 7.5 s); the text of each part is a transcript of exactly its audio. Enrollment part: a longer enrollment is cut at the last word ending ≤ 7.5 s (whisper-large-v3 word timestamps place the cut only; if no word ends within 7.5 s, the quietest 20 ms frame of 3.75-7.5 s) and the cut audio is transcribed again with the same ASR as the transcript (indic-transcribe-flex for hi / ta). Donor part: whole converted clips with their bank transcripts while ≤ 7.5 s (a clip is never cut; none fits: no donor part). Guard: a part outside `CPS_MIN`-`CPS_MAX` characters per second is not used (bad donor part: enrollment part alone; bad enrollment part: the whole enrollment with its full transcript). Each prompt's text and choices: `prompts/<vid>.txt`, `.json`. |
| 5 | `src/inference/synthesize.py`, `chunking.py` | **OmniVoice synthesis** with our LoRA adapter (blend-back 0.75) and language prompt vectors; texts longer than ~10 s are split at punctuation into chunks generated separately (pauses 0.25 / 0.15 / 0.075 s); 32 steps, OmniVoice's denoise token on. |
| 6 | `src/inference/align.py`, `join.py`, `vad.py` | **Joining the chunks**: per-chunk level (≤ ±4 dB) and spectrum (≤ ±3 dB per band) alignment, no pitch; smooth join: each chunk cut to Whisper words ∪ Silero VAD speech (60 / 100 ms margins, inner non-speech > 0.30 s shortened to 0.30 s), room tone so that the heard gap equals the pause. |

`src/inference/pipeline.py` runs the steps; `src/inference/cli.py` is the command line. It runs two systems:
`final`, and `voice_gain_baseline` (the Part 1 voice-gain baseline: the final chosen Part 2 system trained with the Part 1 baseline manifest (the PS 7-step recipe, about 23 h of Bhojpuri) instead of the full Part 1 pipeline manifest, as the problem statement prescribes). The declared PS Part 2 baseline, `zero_shot`, is the base OmniVoice cloning the original enrollment
directly, with the automatic transcript of that enrollment as the prompt text (`src/inference/baseline_cli.py`,
`scripts/run_baseline.sh`). The voice-gain baseline's OmniVoice adapter is trained with exactly the final system's settings, including the GOP loss; the frozen GOP recogniser that this loss uses is its own (`weights/voice_gain_baseline/gop_recognizer`: the final system's recogniser recipe trained on the baseline's own training targets), and so is its donor bank (`bank_voice_gain_baseline`): it differs from the final system only in its Part 1 training data. One exception lies in how the training prompts were drawn. The final system's prompt plan (`src/training/pairs/prompts.py plan`, arms `nn,rand`) also drew a random-donor control arm (`rand`, left over from the round-2 comparison) that is never trained on. Its draws come from the same random stream as the trained `nn` donors, so the two systems' training prompts also differ slightly for this reason, not only through the Part 1 data. The baseline's plan uses `nn` only, and retraining to remove the difference was not feasible. The GOP loss had no measurable overall effect (experiment 14; significant cells: Bhojpuri main-ASR CER -0.004 [-0.007, -0.001], Bhojpuri UTMOSv2 +0.046 [+0.010, +0.080] and Hindi ECAPA +0.009 [+0.000, +0.018], better; Bhojpuri WavLM-SV -0.002 [-0.004, -0.000], Hindi target-language identification -0.045 [-0.074, -0.017] and Tamil Part 4 speaker similarity -0.163 [-0.335, -0.002], worse).

## Quick start

Every command runs from any folder; each script changes to the repository root itself and prints its help with `-h`.
Every shell runner lives in `scripts/`; each runs on one machine (a sliced stage takes `J NJ`, so its slices can be
spread over machines with any scheduler).

```bash
bash scripts/setup_envs.sh                         # 1. three environments -> envs/{main,denoise,seedvc}; prints the exports
export P2_PYTHON=$PWD/envs/main/bin/python P2_OMNI_PYTHON=$PWD/envs/main/bin/python \
       P2_SEEDVC_PYTHON=$PWD/envs/seedvc/bin/python P2_DENOISE_PYTHON=$PWD/envs/denoise/bin/python
bash scripts/download.sh                           # 2. public checkpoints -> models/, Seed-VC + UTMOSv2 code -> third_party/
python fetch_large_files.py                        # 3. trained weights + donor banks -> large/ (SHA-256 verified)

# 4. one item
bash scripts/run_inference.sh --enroll me.wav --enroll-lang hi \
     --text "का हाल बा, सब ठीक बा?" --lang bho --out out.wav
# 4'. a batch (CSV columns enrollment, enroll_lang, text, lang, key [, out, inputs_dir]), slice J of N
bash scripts/run_inference.sh --batch items.csv --out-dir out/ [--part J --parts N] [--system voice_gain_baseline]

bash scripts/run_tests.sh                          # unit tests (CPU, seconds)
```

| Script | What it runs |
|---|---|
| `scripts/setup_envs.sh [ENV_ROOT] [--python313 PY] [--python310 PY] [--cpu-torch]` | creates the main, DeepFilterNet and Seed-VC environments from the three requirements files and prints the variables to export |
| `scripts/download.sh [MODELS_DIR] [--inference-only] [--no-deepfilternet]` | every public checkpoint at its pinned revision, the Seed-VC and UTMOSv2 code at their pinned commits, the DeepFilterNet 3 weights (`tools/download_models.py`) |
| `scripts/run_inference.sh` | **inference**, one item or a batch; checks the inputs, the environments, the models and `large/` first, then calls `python -m src.inference.cli` |
| `scripts/prepare_inputs.sh`, `scripts/run_baseline.sh`, `scripts/check_outputs.sh` | output lock: released inputs -> items CSV; the zero-shot PS baseline on an items CSV; completeness check of the outputs (see "Output lock") |
| `scripts/prepare_part1_voice.sh` | the Part 1 voice items (30 pooled Bhojpuri held-out sentences x the `part1_speaker`, PS Appendix A; see "Part 1 voice outputs") |
| `scripts/select_donors.sh --in enrollments.csv --out picks.csv [--preprocess]` | step 2 alone: the donor picked for each enrollment |
| `scripts/run_training.sh all` / `STAGE [--system S] [ARGS]` / `list` | **training** of the final weights (every stage in order, or one stage) |
| `scripts/run_evaluation.sh build / generate / score / report / testsets / all` | evaluation stages on the v4b set (`report` / `all` write `$P2_RESULTS_DIR/v4b/`; the tracked `results/v4b/` is a historical run of an earlier pipeline); `submitted all / link / score / report / check`: the v4b evaluation of the submitted system (`$P2_RESULTS_DIR/v4b_submitted/`); `ps_score items / measure / aggregate`: PS points on the released items; `part4`, `optional` |
| `scripts/run_tests.sh [NAME ...]` | all unit tests |
| `scripts/check_donor_match.sh`, `scripts/check_bank_match.sh` | reproduction checks of the donor picks and of the bank |

### One command per headline result

| Result | Command |
|---|---|
| Speech for an items CSV (final system) | `bash scripts/run_inference.sh --batch items.csv --out-dir out/` |
| The final trained weights (OmniVoice LoRA + prompts, Seed-VC, both systems) and both systems' donor banks | `bash scripts/run_training.sh all` |
| **Development evaluation:** the submitted system on the 720-item v4b set (final and voice-gain baseline generated by `run_inference.sh --batch`, vs the PS baseline, voice gain, optional earlier runs); writes its tables to `$P2_RESULTS_DIR/v4b_submitted/` | `bash scripts/run_evaluation.sh submitted all out_v4b/ [--earlier final_previous=<earlier final details CSV>]` |
| Part 2 outputs for the released inputs (system + baseline, checked) | see "Output lock" below |
| Part 1 voice outputs (30 held-out sentences, final + voice-gain baseline) | see "Part 1 voice outputs" below |
| **Final headline:** PS Part 2 points with 95 % CIs on the released items (after the answers are released) | `bash part2/scripts/reproduce_ps_points.sh --inputs <released>/part2 --answers <released>/part2 --seed <released seed> --own-team <our team id>` from the repository root: output lock + check + `ps_score items`, `measure`, `aggregate` in one run (step by step: "Output lock" and "PS points on the locked outputs" below) |
| Summary of the result tables (`RESULTS.md` next to `$P2_RESULTS_DIR`) | `python -m src.evaluation.overall_results` |

Every evaluation command writes its aggregate tables to `$P2_RESULTS_DIR/<name>/` (default `results/` at the repository
root) and its per-item tables and audio under `$P2_EVAL_DIR`. `results/` and `RESULTS.md` hold the tracked aggregate tables of the
reported runs (re-running a command rewrites them); `$P2_EVAL_DIR` (per-item tables and audio) is not tracked.

## Setup

### Environments

| Environment | Requirements | Python | Used by | Variable |
|---|---|---|---|---|
| main | `requirements.txt` (torch 2.11.0 CUDA 12.8, OmniVoice 0.2.1, transformers 5.16.1, peft, speechbrain, silero-vad 5.1.2, …) | 3.13 | steps 1, 2, 4, 5, 6; training; evaluation | `P2_PYTHON` (and `P2_OMNI_PYTHON` for the OmniVoice training stages; default: `P2_PYTHON`) |
| DeepFilterNet | `requirements-denoise.txt` (torch 2.0.1 CPU, deepfilternet 0.5.6, numpy 1.26.4) | 3.10 | step 0, round-4 cleaning | `P2_DENOISE_PYTHON` |
| Seed-VC | `requirements-seedvc.txt` (torch 2.11.0, transformers 4.46.1) | 3.13 | step 3, Seed-VC training | `P2_SEEDVC_PYTHON` |

`scripts/setup_envs.sh` creates all three (virtual environments; torch is installed first from the PyTorch index,
then the requirements file). Every package is pinned with `==`. The DeepFilterNet package asks `git` for its version;
the pipeline puts a stub `git` (`src/inference/nogit/git`, exits 128) first on `PATH`. Seed-VC v1 imports `munch` and
`dac`; minimal stand-ins are in `src/inference/seedvc_stubs/`. GPU: any CUDA GPU (the reported runs used A100 80 GB);
the DeepFilterNet step runs on the CPU (about 0.07 × real time).

### Configuration

Every location comes from an environment variable with a default inside the repository (`include/config.py`,
`src/training/settings.py`, `src/evaluation/settings.py`). Absolute paths are safest.

| Variable | Default | Meaning |
|---|---|---|
| `P2_MODELS_DIR` | `models/` | public checkpoints, one folder per model |
| `P2_LARGE_DIR` | `large/` | trained weights (`weights/`) and the donor banks (`bank/`, `bank_voice_gain_baseline/`) |
| `P2_BANK_DIR` | `<P2_LARGE_DIR>/bank` | the final system's donor bank |
| `P2_VG_BANK_DIR` | `<P2_LARGE_DIR>/bank_voice_gain_baseline` | the voice-gain baseline's donor bank |
| `P2_WORK_DIR` | `work/` | outputs and intermediate files (`inference/`, `training/`, `eval/`) |
| `P2_SEEDVC_CODE` | `third_party/seed-vc` | the public Seed-VC code at its pinned commit |
| `P2_UTMOS_CODE` | `third_party/UTMOSv2` | the public UTMOSv2 code at its pinned commit (training bank scores, evaluation) |
| `P2_DF_MODEL_DIR` | unset (deepfilternet's own cache) | optional local DeepFilterNet3 folder (`config.ini`, `checkpoints/`); either way its files must match `DF_CHECKPOINT_SHA256` (`include/config.py`), checked before every use |
| `P2_ECAPA_SAVEDIR` | `<P2_WORK_DIR>/cache/ecapa` | speechbrain's working folder for ECAPA |
| `P2_SEED` | `42` | the global seed of every entry point |
| `P2_PYTHON`, `P2_OMNI_PYTHON`, `P2_SEEDVC_PYTHON`, `P2_DENOISE_PYTHON` | `python`, `P2_PYTHON`, `python`, `python3.10` | the environments above |
| `P2_DATA_DIR` | `data/` | public datasets (training and evaluation only) |
| `P2_PART1_MANIFESTS` | `<P2_DATA_DIR>/part1_manifests/bhojpuri` | Part 1 Bhojpuri manifests (`pipeline_manifest_full.csv`, `baseline_pipeline_manifest.csv`) |
| `P2_HELDOUT_DIR` | `src/training/heldout` (shipped) | held-out evaluation material never trained on (see "Training") |
| `P2_EVAL_DIR`, `P2_RESULTS_DIR` | `<P2_WORK_DIR>/eval`, `results/` | evaluation items, audio and per-item details; aggregate reports (`results/`: the tracked tables of the reported runs) |
| `P2_EVAL_DENOISED_DIR` | unset | optional: denoised enrollments (`<file id>.wav`) for the extra speaker-similarity columns `sim_den`, `ecapa_den` |
| `P2_EVAL_DEV_MANIFEST`, `P2_EVAL_BHO_DEV`, `P2_EVAL_BHO_BASELINE`, `P2_EVAL_TRAIN_TEXTS`, `P2_TESTSET_DIR` | see `src/evaluation/settings.py` | inputs of the evaluation-set builder |
| `P2_BOOTSTRAP_SEED` | `0` | bootstrap seed of the reports (set it to the released seed) |
| `P2_ENV_SETUP` | unset | optional file sourced by every `scripts/*.sh` first (environment activation, `P2_*` exports) |
| `P2_SYSTEM` | `final` | training: the system whose Bhojpuri data a per-system stage uses (`run_training.sh --system` sets it) |
| `P2_PART4_CODE`, `P2_PART4_PYTHON`, `P2_PRON_PYTHON`, `P2_PART4_DELIVERY_PYTHON`, `P2_CONV_PYTHON` | `../part4`, … | the team's Part 4 evaluator (part4/ in this repo) and its environments (`src/evaluation/part4_metrics.py`) |
| `P2_PART4_WORK`, `P2_PART4_RESULTS`, `P2_PRON_DEVICE` | see `src/evaluation/part4_metrics.py` | its work folder, results folder and the pronunciation scorer's device |
| `P2_SILERO_PKG` | the importable `silero_vad` package | `tools/freeze_hashes.py`: the Silero VAD package folder to hash |

## Models and data

Accept the terms of the gated repositories `bodhan-ai/indic-transcribe-flex` and `bodhan-ai/indic-transcribe-core`
on Hugging Face (`-flex` is needed for inference too: the hi / ta enrollment transcript), log in with `hf auth login`,
then:

```bash
bash scripts/download.sh                  # everything; or --inference-only
# the same, step by step:
python tools/download_models.py models    # every model of include/config.py HF -> $P2_MODELS_DIR/<name> (default models/<name>)
python tools/download_models.py seedvc-code   # -> $P2_SEEDVC_CODE (default third_party/seed-vc), pinned commit
python tools/download_models.py utmos-code    # -> $P2_UTMOS_CODE (default third_party/UTMOSv2), pinned commit
$P2_DENOISE_PYTHON tools/download_models.py deepfilternet   # -> deepfilternet's cache or $P2_DF_MODEL_DIR; SHA-256 checked
```

Every revision and licence below is the one in `include/config.py` (the `HF` table); the code only ever loads these
local folders, never a Hub id.

| Folder under `models/` | Model | Revision | Licence | Used for |
|---|---|---|---|---|
| `omnivoice` | k2-fsa/OmniVoice (incl. the Higgs audio tokenizer, `audio_tokenizer/`) | c5fdb5cc | CC-BY-NC (weights), Apache-2.0 (code); `audio_tokenizer/`: Boson Higgs Audio 2 Community License (`NOTICE`) | step 5; training base; `zero_shot` baseline |
| `whisper-large-v3` | openai/whisper-large-v3 | 06f233fe | Apache-2.0 | step 4 and 6 word timestamps; PS CER tool; English CER filter |
| `spkrec-ecapa-voxceleb` | speechbrain/spkrec-ecapa-voxceleb | 0f99f2d0 | Apache-2.0 | step 2 donor retrieval; bank building; ECAPA metric |
| `seed-vc` | Plachta/Seed-VC (`DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned.pth`; `se_db.pt` for training) | 257283f9 | GPL-3.0 | step 3 base, Seed-VC training |
| `whisper-small` | openai/whisper-small | 973afd24 | Apache-2.0 | step 3 content encoder |
| `campplus` | funasr/campplus | e4b6ede7 | Apache-2.0 | step 3 style encoder |
| `bigvgan-v2-22khz-80band-256x` | nvidia/bigvgan_v2_22khz_80band_256x | 633ff708 | MIT | step 3 vocoder |
| `wavlm-base-plus-sv` | microsoft/wavlm-base-plus-sv | feb593a6 | CC-BY-SA-3.0 (microsoft/UniSpeech `LICENSE`, linked from the model card) | PS speaker-similarity tool (evaluation) |
| `indic-transcribe-flex` | bodhan-ai/indic-transcribe-flex (gated) | ecba9bac | Indic Open Model License v1.0 | step 4 enrollment transcript hi / ta (inference; also the baseline); main-ASR CER hi / ta (evaluation); round-4 CER filter (training) |
| `indic-transcribe-core` | bodhan-ai/indic-transcribe-core (gated) | e083ab7d | Indic Open Model License v1.0 | main-ASR CER bho (evaluation) |
| `utmosv2` | sarulab-speech/UTMOSv2 (`fold0_s42_best_model.pth`) | 506474f2 | MIT | predicted MOS (bank floor, evaluation) |
| `wav2vec2-base` | facebook/wav2vec2-base | 0b5b8e86 | Apache-2.0 | UTMOSv2's SSL backbone |
| `openvoice-v2-converter` | myshell-ai/OpenVoiceV2 (`converter/`) | f36e7edf | MIT | Seed-VC training (timbre perturbation) |
| — | Silero VAD 5.1.2 | pip package `silero-vad==5.1.2` | MIT | step 6 (the model ships inside the package) |
| — | DeepFilterNet3 (deepfilternet 0.5.6) | pinned by SHA-256 (`DF_CHECKPOINT_SHA256`) | MIT / Apache-2.0 | step 0; round-4 cleaning |
| `third_party/seed-vc` | github.com/Plachtaa/seed-vc | 51383efd | GPL-3.0 | step 3 and Seed-VC training code |
| `third_party/UTMOSv2` | github.com/sarulab-speech/UTMOSv2 | cc2700db | MIT | UTMOSv2 code |

```
models/                              (= $P2_MODELS_DIR)
├── omnivoice/                       (… audio_tokenizer/)
├── whisper-large-v3/   whisper-small/   wavlm-base-plus-sv/   spkrec-ecapa-voxceleb/
├── seed-vc/                         DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned.pth, se_db.pt
├── campplus/                        campplus_cn_common.bin
├── bigvgan-v2-22khz-80band-256x/    bigvgan_generator.pt, config.json
├── indic-transcribe-flex/   indic-transcribe-core/
├── utmosv2/                         fold0_s42_best_model.pth
├── wav2vec2-base/
└── openvoice-v2-converter/          converter/{checkpoint.pth, config.json}
third_party/seed-vc/   third_party/UTMOSv2/
```

Datasets (training and evaluation only; inference reads none): every source, its licence, revision and the hours used
are in `data_manifest.csv` (`pipeline_manifest_hours` = hours selected for training the final system, `baseline_manifest_hours` = for the voice-gain baseline; per source the larger of the OmniVoice and Seed-VC selections, both given in `use`). The only Bhojpuri speech is the Vaani pool at the PS-pinned revision `9e6ed4f9`, through
the Part 1 manifests.

## Trained weights and donor banks (large files)

**All** trained weights (OmniVoice LoRA and language prompts, Seed-VC, the voice-gain baseline's weights, the GOP
recogniser) and the two donor banks live in the large-files folder, `large/` at the repository root (= the default
`P2_LARGE_DIR`; put it elsewhere and set `P2_LARGE_DIR`):

```
large/                                   (= $P2_LARGE_DIR)
├── weights/
│   ├── omnivoice_lora/{adapter/, prompts/}          final system: LoRA adapter + language prompt vectors
│   ├── seedvc/{ema-8000.pth, config.yml}             final system: Seed-VC
│   ├── voice_gain_baseline/
│   │   ├── omnivoice_lora/{adapter/, prompts/}
│   │   ├── seedvc/{ema-8000.pth, config.yml}
│   │   └── gop_recognizer/{model.pt, vocab.json}    its own frozen judge of the GOP loss (training only)
│   └── gop_recognizer/{model.pt, vocab.json}        final system: frozen judge of the GOP loss (training only)
├── bank/                                            the final system's donor bank
│   ├── bank.parquet          one row per donor speaker: speaker, lang, gender, clips, texts, …
│   ├── emb_ecapa.npy         row-aligned ECAPA embeddings
│   ├── means.json            per-language mean embeddings and the same-person guard
│   ├── clips_manifest.csv    every donor clip
│   ├── clips/<clip id>.wav   the donor audio converted at inference (step 3)
│   └── raw/<hash>.wav        each donor's native recording (training only; file names = first 20 hex digits of
│                             the SHA-256 of the original name; inference never reads raw/)
└── bank_voice_gain_baseline/                        the voice-gain baseline's donor bank (same layout)
```

Each system has its own donor bank, built by the same code from its own data: the hi / ta / en speakers are the same in
both (the shared candidates), the Bhojpuri speakers come from the system's own Bhojpuri training data (the Part 1
pipeline manifest for the final system, the baseline manifest for the voice-gain baseline), and so do the language
means. A system's bank gives the donors of its training prompts and of its inference (`--system` picks it).

Names: OmniVoice codes audio with the Higgs Audio v2 tokenizer, whose licence requires "Higgs Audio 2" at the beginning
of the name of any model or software trained or improved with it and distributed (`NOTICE`). The released names are
**Higgs Audio 2 Cross-Lingual Voice Cloning** (this Part 2 system), **Higgs Audio 2 OmniVoice LoRA (final)**
(`weights/omnivoice_lora/`), **Higgs Audio 2 OmniVoice LoRA (voice-gain baseline)**
(`weights/voice_gain_baseline/omnivoice_lora/`) and **Higgs Audio 2 GOP Recogniser** (`weights/gop_recognizer/`, and the
voice-gain baseline's own in `weights/voice_gain_baseline/gop_recognizer/`); the folder names, and so every path and hash, are unchanged.

Licences (`data_manifest.csv`, `NOTICE`; licence texts in `LICENSES/`): the OmniVoice LoRA adapters and prompts and the
GOP recognisers are released under CC-BY-NC (the OmniVoice weights' licence); the final system's adapter and GOP
recogniser, trained on indic-transcribe-core transcriptions, are also Derivatives under the Indic Open Model License
v1.0 and made available under it. The Seed-VC checkpoints and this folder's Seed-VC code (`NOTICE` section 1) are
GPL-3.0, and the donor banks CC-BY-4.0: their clips and transcripts come from Vaani, IndicVoices, IndicVoices-R and
Svarah, all CC-BY-4.0; `NOTICE` gives their attribution and the changes made.
Built with indic-transcribe-core from Bodhan AI / AI4Bharat. Built with indic-transcribe-flex from Bodhan AI / AI4Bharat.
Built with Higgs Materials licensed from Boson AI USA, Inc., Copyright Boson AI USA, Inc., All Rights Reserved and
Meta Llama 3 licensed under the Meta Llama 3 Community License, Copyright Meta Platforms, Inc., All Rights Reserved.

They are not in git. They are stored in a publicly readable S3 bucket at fixed object versions and listed, with their
SHA-256, in `large_files.tsv` (written by `python -m tools.make_large_files_tsv`). Each file downloads over plain HTTPS,
no account or tool needed: the `url` column is each file's direct link,
`https://<bucket>.s3.ap-south-1.amazonaws.com/<key>?versionId=<s3_version_id>` (bucket and key from the `s3_uri` column,
e.g. `https://rime-weights.s3.ap-south-1.amazonaws.com/part2/large/bank/bank.parquet?versionId=...`); the AWS CLI is the
fallback.

```bash
python fetch_large_files.py            # download every missing file (HTTPS at the pinned version, 16 at a time: --jobs) and verify every SHA-256
python fetch_large_files.py --check    # verify only (exit 1 if a file is missing or differs)
```

## Inference

```bash
python -m src.inference.cli --enroll E.wav --enroll-lang hi --text "..." --lang bho --out out.wav \
    [--key ITEM_ID] [--system final|voice_gain_baseline] [--seed 42]
python -m src.inference.cli --batch items.csv --out-dir OUT [--part J --parts N] [--system ...]   # CSV columns:
    # enrollment, enroll_lang, text, lang, key [, out, inputs_dir]  (other columns ignored; an enrollment_text column is dropped)
bash scripts/run_inference.sh --batch items.csv --out-dir OUT --part J --parts NJ [--system ...]          # slice J of NJ
python -m src.inference.select_donors --in enrollments.csv --out picks.csv [--preprocess]          # step 2 alone
```

(`scripts/run_inference.sh` and `scripts/select_donors.sh` wrap these with input checks.) A relative enrollment path
in a batch CSV is relative to `<CSV folder>/<inputs_dir>` (`inputs_dir`, written by `prepare_inputs`, is the released
inputs folder relative to the CSV; without it, the CSV's folder); a relative `out` is relative to `--out-dir`, and `out`
defaults to `<out-dir>/<safe(key)>.wav` (`safe`: every run of characters outside `[A-Za-z0-9_.-]` becomes `_`);
existing outputs are kept. A failure that belongs to one enrollment, voice or item (for example an almost silent
enrollment: the loudness stage fails or its transcript is empty) skips only the items it affects, each with a
`SKIPPED <key>: <reason>` line; every other item is still written and the run then exits non-zero listing the skipped
items. Re-running fills only what is missing.
`--key` sets the generation seed (`seed_for(key)` = first 8 hex digits of sha1("42|key"); chunk i uses seed + i). There
is no gender input: the nearest bank voice over both genders is the donor. `--system voice_gain_baseline` loads that
system's trained weights and its donor bank.

Intermediate files go to `$P2_WORK_DIR/inference/` and are reused: `denoised/` and `processed/` (steps 0-1;
enrollments identified by the SHA-256 of their file), `<system>/conv/` (step 3), `<system>/anchors/` and
`<system>/prompts/` (step 4), `transcripts/processed_<id>_<lang>.json` (the enrollment transcript and the ASR that
made it), `<system>/picks.csv` (every donor choice, with the enrollment transcript and its ASR). Steps 0 and 3 run in their own environments
as subprocesses; the rest in the main process.

## Output lock (released Part 2 inputs)

The released inputs (enrollment clips, their language, the reference-sentence texts and target languages; never
`answers/`) become one items CSV; the final system and the declared baseline read the same CSV and write
`<out-dir>/<team_id>/<item_id>.wav` (24 kHz, 16-bit mono), one output per input, generation seed `seed_for(key)` with
key = the PS item id `team_id/item_id`. Our own team's speakers are excluded. The items CSV holds no absolute path:
`enrollment` is relative to the inputs folder and `inputs_dir` is the inputs folder relative to the CSV.

**Every input gets exactly one output** (a part with a missing output scores 0). If a step fails for one enrollment,
voice or item (an unreadable or near-silent recording, a failed conversion), the batch does not stop: step 0 denoises
one enrollment at a time and an enrollment that still fails is used without denoising; a failed loudness stage uses the
original enrollment; Seed-VC converts one voice at a time; a failed transcription gives an empty transcript. An item
whose normal path still raises an error then gets one deterministic fallback output (same seed `seed_for(key)`), in
this order: **F1** the same adapter prompted with the enrollment alone and its automatic transcript; **F2** if that
fails, the same adapter prompted with a fixed donor voice of the target language (the bank row with the smallest
speaker id); **F3** if that fails too, silence whose length follows the text. Each case prints a FALLBACK line and is
listed in `<P2_WORK_DIR>/inference/<system>/fallbacks.json`. The baseline command writes silence for an item it cannot
generate. Fallbacks run only after an error and produce one output per input, so nothing picks between generations. If
every enrollment or every voice fails, the run stops (a broken setup, not a bad input).

**Run every command from the repository root** (`cd` to the folder that holds `part1/ part2/ ...`), so that the outputs
land in the root `outputs/part2/` that the team packer reads (each script resolves relative paths against the folder
it was called from). Put the released inputs and answers under the repository root as well (e.g. `released/`):
the CSVs below store paths relative to each other, which then stay short and name no outside folder (the tools warn
otherwise).

```bash
# 1. inputs -> items CSV (CPU): one item per pooled speaker x reference sentence; prints and saves what it decided.
#    The released folder with one folder per team:
bash part2/scripts/prepare_inputs.sh --inputs <released>/part2 --own-team <our team id> \
     --out scratch/part2/items.csv --report scratch/part2/prepare_report.json
#    One team's set (e.g. the mid-term test-set layout <dir>/inputs/ + <dir>/answers/), with that team's id:
bash part2/scripts/prepare_inputs.sh --inputs <dir> --team-id <their team id> --own-team <our team id> \
     --out scratch/part2/items.csv --report scratch/part2/prepare_report.json
#    Check that `teams` in the report are the real team IDs (they become the keys, the seeds and the Appendix A
#    order); a folder that looks like one team's set is refused without --team-id.
# 2. the final system, slices J = 0..N-1 in parallel (one GPU each)
bash part2/scripts/run_inference.sh --batch scratch/part2/items.csv --out-dir outputs/part2/final --part J --parts N
# 3. the declared PS baseline (zero-shot base OmniVoice), slices J = 0..N-1 in parallel (one GPU each)
bash part2/scripts/run_baseline.sh  --batch scratch/part2/items.csv --out-dir outputs/part2/zero_shot --part J --parts N
# 4. completeness (CPU): every item exactly one readable, non-silent 24 kHz 16-bit mono WAV; exit 1 lists problems
for S in final zero_shot; do
  bash part2/scripts/check_outputs.sh --batch scratch/part2/items.csv --out-dir outputs/part2/$S \
       --manifest scratch/part2/manifest_$S.csv
done
```

Packing: `outputs.zip` and `outputs_hash.txt` are made once for the whole team by the team packer (root `README.md`);
Part 2 contributes `outputs/part2/final/` and `outputs/part2/zero_shot/` (the WAVs). The items CSV, the report and the
manifests are working files (kept outside `outputs/` above): they go to `evaluation.zip`, not into `outputs.zip`.

Slices of one batch may run at the same time with the same `P2_WORK_DIR`: every stage file (denoised, processed and
converted clips, anchors, prompts) is written under a temporary name and renamed into place, and `picks.csv` is merged
under a lock, so a slice never reads another slice's half-written file. Re-running steps 2-3 only fills missing outputs (existing ones are never regenerated or replaced). The tables of the
inputs are read by column role with common spellings (`python -m src.inference.prepare_inputs -h`); `--col
ROLE=COLUMN` names a column the reader does not know. The baseline transcribes the original enrollment with the same
rule as the system (`transcripts/original_<id>_<lang>.json`, log in `$P2_WORK_DIR/inference/zero_shot/`).

### Part 1 voice outputs (30 held-out sentences, final and voice-gain baseline)

PS Part 1 "Voice": the seed picks 30 pooled held-out sentences in Bhojpuri (Appendix A `part1_sentences`, m = 30) and
one pooled Part 2 speaker from a team that does not work in Bhojpuri (`part1_speaker`, m = 1; every pooled speaker if
there is none). Both systems read all 30 in that speaker's voice, from one items CSV (`lang = bho`, key =
`team_id/item_id` of the sentence). `src/inference/prepare_part1_voice.py` makes the selection with the Appendix A code
of `src/evaluation/bootstrap.py` (`ps_select`) and the released seed.

```bash
bash part2/scripts/prepare_part1_voice.sh --sentences <released pooled Part 1 held-out sentences (Bhojpuri)> \
     --speakers <released>/part2 --seed <released seed> --own-team <our team id> \
     --out scratch/part1_voice/items.csv --report scratch/part1_voice/report.json
for SYS in final voice_gain_baseline; do
  bash part2/scripts/run_inference.sh --batch scratch/part1_voice/items.csv \
       --out-dir outputs/part1/voice/$SYS --system $SYS [--part J --parts N]
  bash part2/scripts/check_outputs.sh --batch scratch/part1_voice/items.csv --out-dir outputs/part1/voice/$SYS
done
```

If the organisers' listeners reject a selected sentence, add `--drop <key or item id>[,...]` and run it again: the
rejected sentences leave the candidates and the next ones in the same hash order replace them (PS Part 1 "Voice").
`--sentences` takes one folder per team (`<team>/[part1/][inputs/]*.csv`), one team's set with `--sentences-team T`,
or a table with a `team_id` column; rows of a table with a language column are kept only when Bhojpuri. The Bhojpuri
teams are those of the pooled sentences, plus `--own-team` (required) and `--part1-teams`. Our own sentences stay
candidates: Appendix A's `part1_sentences` has no "except your own", every team in the language reads the same 30, and
the organizers drop a team's own sentences when they score it ("Your score uses only the sentences that your team did
not write"); the report counts ours (`own_sentences_in_pool`, `own_sentences_selected`). The report lists the candidates, the
chosen speaker and the 30 sentence ids. The items CSV and the report stay in `scratch/` (they go to `evaluation.zip`).

### PS points on the locked outputs (after the answers are released)

```bash
E="bash part2/scripts/run_evaluation.sh ps_score"
# a. output-lock items CSV + released answers -> the scorer's items (item_id = team_id/item_id, reference = real recording)
$E items --items scratch/part2/items.csv --answers <released answers: <released>/part2, or one team's <dir>> \
         --out scratch/part2/ps/items_ps.csv
# b. Whisper-large-v3 CER and WavLM-SV of both systems and of the real recordings, slices in parallel (GPU)
$E measure --items scratch/part2/ps/items_ps.csv --out scratch/part2/ps \
           --system final=outputs/part2/final --system zero_shot=outputs/part2/zero_shot --part J --parts N
# c. ratios to the real recordings, points, PS Appendix A 95 % CIs (CPU)
$E aggregate --items scratch/part2/ps/items_ps.csv --out scratch/part2/ps --seed <released seed>
```

`measure` and `aggregate` also take `--items scratch/part2/items.csv --answers <dir>` directly. In an output folder the
scorer finds `<team_id>/<item_id>.wav` (the layout above) as well as `<safe(item_id)>.wav`.

### What Part 2 puts in evaluation.zip

- `ps/`: `details_<source>.csv` (per item: Whisper transcript, CER, WavLM-SV), `ps_measures.csv`, `points.csv`,
  `REPORT.md`, and `items_ps.csv` (relative paths) from the commands above;
- `manifest_final.csv`, `manifest_zero_shot.csv` (`check_outputs`: key, file, lang, duration, sample rate, SHA-256 of
  every output), `items.csv` and `prepare_report.json` of the output lock, and the same for the Part 1 voice items;
- the per-item tables of the v4b evaluation of the submitted system (no audio paths).

## Training

Everything that produced the trained weights: data selection, the Bhojpuri data of either system, the donor bank,
training prompts and pairs, long targets, round-4 cleaning, the GOP recogniser, OmniVoice and Seed-VC training.
`bash scripts/run_training.sh all` runs every stage in order; its `all_stages` function lists each stage with its
slice count and config, and each `for` loop in it is a set of independent slices (`J NJ`) that can run in parallel.
`bash scripts/run_training.sh STAGE [--system S] [ARGS]` runs one stage (`list` prints them).

**System switch.** `--system final|voice_gain_baseline` (per-system stages) selects the Bhojpuri training data: the
Part 1 pipeline manifest (`pipeline_manifest_full.csv`) or the Part 1 baseline manifest
(`baseline_pipeline_manifest.csv`, PS 7-step recipe). Two things differ from training on exactly the frozen
`pipeline_manifest.csv`: (1) training uses a fixed subset of it (the 50 dev speakers held out; OmniVoice 2-15 s and
<= 150 clips per speaker, Seed-VC 1.5-15 s and <= 100), the same rule for both systems; (2) the final system reads
`pipeline_manifest_full.csv`, the same pairs and audio with one extra column, `transcript_before_romanization` (the
all-Devanagari transcript before English words were put in Latin script), used as the text of a pair half of the time
(`src/training/pairs/layout.py`); the baseline manifest has no such column, so the voice-gain baseline always uses its
one transcript. Both manifests are hashed in ../freeze.txt.

**Held-out material.** Training reads `P2_HELDOUT_DIR`: `texts.txt` (one evaluation sentence per line) and
`speakers.txt` (one evaluation speaker id per line), via `src/training/common.py: load_heldout`. Clip selection
(`data/select_clips.py`) drops every clip whose normalised text is a held-out sentence; the long targets
(`data/long_targets.py`) drop every held-out speaker (`heldout_speaker`: equal to, or a suffix of, the speaker id).
The evaluation enrollees are dev speakers, which selection removes from all training data. The lists the shipped
weights were trained with are in the repository, `src/training/heldout/` (the default of `P2_HELDOUT_DIR`): 66 texts
(the Hindi, Tamil and English evaluation texts and enrollment texts, and the texts of the team-recorded comparison
voice; the Bhojpuri evaluation items are held out by speaker, the 50 dev speakers) and 36
evaluation speaker ids (the v4b and dev24 sets).

**Locations.** Inputs: `P2_DATA_DIR`, `P2_MODELS_DIR`, `P2_SEEDVC_CODE`, `P2_UTMOS_CODE`, `P2_PART1_MANIFESTS`,
`P2_HELDOUT_DIR`, the GOP recognisers in `large/weights/gop_recognizer` and `large/weights/voice_gain_baseline/gop_recognizer` (configs refer to the large-files folder as
`{LARGE}` and to the work folder as `{WORK}`). Outputs under `<P2_WORK_DIR>/training/{shared,final,voice_gain_baseline}`.

| Stage | Module (`src/training/`) | Output |
|---|---|---|
| census of hi/ta/en sources | `data/census.py` | shared/census |
| selection (dev speakers, caps, temperature balance) | `data/select_clips.py` | shared/manifests/{omni,vc,dev} |
| Vaani transcript check (CER > 0.15 dropped) | `data/retranscribe.py` | omni.parquet filtered |
| Latin-English alt transcripts | `data/alt_text.py` | shared/alt_text |
| Vaani Bhojpuri SHA-256 index | `data/vaani_index.py` | shared/vaani_bho_index.parquet |
| Bhojpuri manifests (join on audio_sha256) | `data/bho_manifest.py` | `<system>`/manifests |
| donor candidates + same-person guard | `bank/candidates.py` | shared/codebook |
| donor bank of each system (UTMOSv2 floor + k-means) | `bank/bank.py` | `<system>`/bank |
| training prompts (retrieved donors) | `pairs/prompts.py`, `seedvc/convert.py` | `<system>`/prompts |
| codec tokens | `tokens/tokens.py`, `tokens/tokens_long.py` | tokens/ |
| round-2 pairs | `pairs/make_pairs.py` (+ `pairs/layout.py`) | `<system>`/pairs/a_nn |
| long / conversational targets + pairs | `data/long_targets.py`, `pairs/make_pairs_long.py` | final/long |
| round-4 cleaning (denoise, loudness, CER > 0.3) | `cleaning/*` | final/clean |
| GOP recogniser of each system | `gop/token_asr.py` | `<system>`/runs/gop_recognizer |
| OmniVoice LoRA + prompts (+ GOP loss) | `omnivoice/train_adapters.py`, `gop/gop_loss.py` | `<system>`/runs/`<config name>` |
| Seed-VC | `seedvc/train_seedvc.py`, `seedvc/data.py` | `<system>`/runs/`<config name>` |

Configs: `src/training/configs/` (one file per run; `run_training.sh` names the run of each stage). Each system's GOP
recogniser is trained for a fixed 51,247 steps, the step at which the shipped final recogniser stopped
(`src/training/settings.py`, `stop_at`).
`bash scripts/run_training.sh all` runs the stages behind the shipped weights. Rounds 3 and 4 of the final system
(`c3_strong_long`, `r4_c3_clean`, stages 8 and 9) were trained (round 3 evaluated in experiment 18; round 4 not evaluated in this repository) but are not shipped; they run with
`bash scripts/run_training.sh later_rounds`.

**Shipped weights and where they come from** (`<work>` = `$P2_WORK_DIR/training`). After training, each run's
checkpoint is copied into the large-files folder:

| `P2_LARGE_DIR/...` | from the run |
|---|---|
| `weights/omnivoice_lora/adapter/`, `prompts/` | `<work>/final/runs/a_gop/checkpoint-30000/adapter/`, `prompts/` (stage 7) |
| `weights/seedvc/ema-8000.pth` | `<work>/final/runs/b_ws_cbt/ema-8000.pth` (stage 6) |
| `weights/voice_gain_baseline/omnivoice_lora/adapter/`, `prompts/` | `<work>/voice_gain_baseline/runs/a_vg/checkpoint-30000/` (stage 6c) |
| `weights/voice_gain_baseline/seedvc/ema-8000.pth` | `<work>/voice_gain_baseline/runs/b_ws_vg/ema-8000.pth` (stage 6) |
| `weights/seedvc/config.yml`, `weights/voice_gain_baseline/seedvc/config.yml` | the Seed-VC model configuration of these runs (the `base_config` preset of `b_ws_*.yml` with the run's settings; identical for both) |
| `weights/gop_recognizer/model.pt`, `vocab.json` | `<work>/final/runs/gop_recognizer/` (stage 6b) |
| `weights/voice_gain_baseline/gop_recognizer/model.pt`, `vocab.json` | `<work>/voice_gain_baseline/runs/gop_recognizer/` (stage 6b) |
| `bank/bank.parquet`, `emb_ecapa.npy`, `means.json`, `raw/` | `<work>/final/bank/` (stage 5, `bank_select`) |
| `bank_voice_gain_baseline/bank.parquet`, `emb_ecapa.npy`, `means.json`, `raw/` | `<work>/voice_gain_baseline/bank/` (stage 5, `bank_select --system voice_gain_baseline`) |
| `bank*/clips/`, `bank*/clips_manifest.csv` | each bank's donor clips as WAV files, exported once from its clip ids (the export is not part of `run_training.sh`) |

Every file is listed with its SHA-256 and S3 object version in `large_files.tsv`; `tools/freeze_hashes.py` writes
`freeze_part2.txt` from the files in `P2_LARGE_DIR`.

## Evaluation

| Measure | Tool | Notes |
|---|---|---|
| Speaker similarity (PS) | microsoft/wavlm-base-plus-sv @ feb593a6, cosine of x-vectors | output vs the ORIGINAL enrollment (never the denoised one) |
| Intelligibility (PS) | openai/whisper-large-v3 @ 06f233fe, greedy, <= 220 tokens, language forced | Bhojpuri forced to `hi` and scored against the all-Devanagari text (`cer`); `cer_rom` = against the romanized PS text |
| CER normalisation (PS) | `include/text.py` | NFC -> lowercase -> strip Unicode punctuation -> collapse whitespace, both sides |
| Main-ASR CER | indic-transcribe-flex (hi, ta), indic-transcribe-core (bho), Whisper (en) | 10 beams, highest raw log-probability |
| ECAPA cosine | speechbrain/spkrec-ecapa-voxceleb | working similarity metric |
| UTMOSv2 | fusion_stage3 fold 0, local weights | PREDICTED MOS, not a human MOS |
| Long clips | `segment.py` | ASR input > 28 s is cut at the quietest 200 ms in the middle half, recursively |
| 95 % CI | `bootstrap.py`, PS Appendix A exactly | SHA-256 draws `seed|bootstrap|measure|r|j`, 1,000 replicates, positions 24 / 974; keys `part2_speaker_similarity/<lang>`, `part2_intelligibility/<lang>`, `part1_voice` (voice gain), `<measure>/<lang>` otherwise; paired = same key for both systems; "hi+ta+en" = languages resampled separately, then averaged |

**Evaluation sets.** **v4b** (720 items): 12 held-out enrollees (2 f + 2 m per enrollment language hi / ta / en,
10-25 s enrollments) × 10 sentences per target language hi / ta / en (360 items) + the same 12 enrollees × 30 held-out
Bhojpuri sentences (360 items): `python -m src.evaluation.evalset v4` then `v4b`. **Test sets** (gold / handwritten /
hard): the team's agent-style sentences, normalised text, voiced by unseen dev enrollees:
`python -m src.evaluation.evalset testsets --enrollees <items.json>`.

**Systems.** `final`, `voice_gain_baseline` (the Part 1 voice-gain baseline: the final chosen Part 2 system trained with the Part 1 baseline manifest (the PS 7-step recipe, about 23 h of Bhojpuri) instead of the full Part 1 pipeline manifest, as the problem statement prescribes); `zero_shot` = the declared PS Part 2 baseline (base k2-fsa/OmniVoice cloning the enrollment directly).

```bash
bash scripts/run_evaluation.sh build                                     # v4 + v4b items and enrollments (CPU)
for S in final zero_shot voice_gain_baseline; do
  for J in $(seq 0 11); do bash scripts/run_evaluation.sh generate $S $J 12; done   # GPU, one slice per GPU in parallel
  for J in $(seq 0 5);  do bash scripts/run_evaluation.sh score    $S $J 6;  done   # GPU
done
bash scripts/run_evaluation.sh report final,zero_shot,voice_gain_baseline           # CPU: merge + $P2_RESULTS_DIR/v4b/
bash scripts/run_evaluation.sh testsets final 0 1 && REPORT=1 bash scripts/run_evaluation.sh testsets final 0 1
```

| File | Purpose |
|---|---|
| `src/evaluation/settings.py` | every evaluation setting (paths from env vars, seeds, ASR, segmentation, bootstrap keys) |
| `src/evaluation/evalset.py` | v4 / v4b / test-set items and enrollments |
| `src/evaluation/generate.py` | v4b-set generation: `src.inference.cli --batch` for final / voice_gain_baseline; zero_shot with the dataset transcript as the prompt text (the frozen baseline, with the automatic transcript, is `src/inference/baseline_cli.py`) |
| `src/evaluation/score.py` | `ps` stage (Whisper CER, WavLM-SV, ECAPA, UTMOSv2) and `main` stage (Indic main ASR) per shard |
| `src/evaluation/segment.py` | > 28 s clips cut at silences for ASR |
| `src/evaluation/asr.py` | indic-transcribe beam ASR, UTMOSv2 wrapper (`include.models.UTMOS` with the evaluation paths) |
| `src/evaluation/merge.py` | shards -> per-item details table |
| `src/evaluation/bootstrap.py` | PS Appendix A selection and bootstrap |
| `src/evaluation/part2_score.py` | PS Part 2 measures on the released items: the answers join (`items`), WavLM-SV and Whisper CER of each system and of the real recordings, per-language ratios capped to [0, 1] (reference <= 0 -> own value), points 2 x / 1.5 x the mean ratio, Appendix A CIs of the ratios (`run_evaluation.sh ps_score`) |
| `src/evaluation/report.py` | means with CI, paired comparisons per language and per (enrollment, target) pair, voice gain |
| `src/evaluation/submitted.py` | evaluation of audio made by the batch inference command: v4b items as a batch CSV, link the audio as `<system>_submitted`, merge + report with earlier per-item scores of the same items (`$P2_RESULTS_DIR/v4b_submitted/`), a per-item CER diagnosis, `check` (every table mean / n / paired difference recomputed from the per-item details) |
| `src/evaluation/optional_claims.py`, `optional_sentences.py` | the optional directions: sentence set, generation / scoring CSVs, per-item tables and CIs (`run_evaluation.sh optional`) |
| `src/evaluation/part4_metrics.py` | the Part 4 evaluator's measures (system, baselines, optional tools) on the Hindi / Tamil items, slices, merge, report (`run_evaluation.sh part4`) |
| `src/evaluation/testsets.py` | test-set report: CER, main-ASR CER, digit recall, WavLM-SV, script-mismatch table |
| `src/evaluation/overall_results.py` | `RESULTS.md`: a summary of the result tables under `$P2_RESULTS_DIR` |
| `scripts/run_evaluation.sh` | runs the stages above (build, generate, score, report, testsets, all, ps_score, submitted, part4, optional) |
| `tests/test_evaluation.py`, `tests/test_ps_score.py` | CPU unit tests (CER, bootstrap incl. the PS worked example, segmentation, aggregation, the PS scorer's inputs incl. the answers join) |

All measures are automatic; no listening test was run.

**Reading the speaker and naturalness measures (2026-12-02, `experiments/30_metric_check_and_prompt_split/`).** The
zero-shot baseline clones the ORIGINAL enrollment, recording noise included; our pipeline denoises the enrollment
first, so its outputs are clean. Every speaker measure (WavLM-SV, ECAPA, the Part 4 CAM++) compares with the original
noisy enrollment, and the Part 4 naturalness scorer `e31_raw` was trained with raw phone / field recordings as its
examples of real speech, so both partly reward copying the enrollment's noise. Control: zero-shot's own outputs passed
through the same DeepFilterNet step (same words, voice and prosody; only the noise removed). On the v4b items:
- `e31_raw`: removing only the noise costs zero-shot -0.047 (hi) / -0.128 (ta), more than our whole gap
  (-0.032 / -0.085); against the denoised zero-shot ours is +0.015 (hi, n.s.) / +0.043 (ta). The e31_raw gap is the
  scorer rewarding noise; UTMOS22 rates ours higher both against zero-shot (+0.19 / +0.22) and against the denoised
  zero-shot (+0.14 / +0.13).
- Speaker similarity: noise explains part of the gap (WavLM-SV vs the original enrollment -0.008 overall, of which
  -0.003 is noise; ECAPA -0.055, of which -0.014). A real gap remains against the denoised zero-shot (WavLM-SV -0.004
  to -0.006, ECAPA -0.03 to -0.04, CAM++ -0.5 to -0.6): it comes from the prompt split (7.5 s of the enrollee + 7.5 s
  of converted donor); 10 s + 5 s raised similarity but was rejected by listening.
- Against the denoised zero-shot, UTMOSv2 favours the denoised zero-shot (-0.07 overall, mostly Bhojpuri) and E52
  does in Hindi (-0.08); intelligibility (Whisper CER) favours ours in every language.
- By enrollment quality (12 enrollees split at the median enrollment SNR, 14.8 dB; SNR = speech power over the power
  our DeepFilterNet step removes): the speaker gap about halves on clean enrollments (WavLM-SV -0.005 clean vs -0.012
  noisy, ECAPA -0.040 vs -0.069, CAM++ -0.45 vs -0.92) but stays significant; against the denoised enrollment the
  ECAPA gap is the same in both halves (-0.019 / -0.018), i.e. the part noise does not explain. The all-enrollee
  numbers are the reported result (the PS scores every released item).
With `P2_EVAL_DENOISED_DIR` set, the scorer also reports WavLM-SV and ECAPA against the denoised enrollment
(`sim_den`, `ecapa_den`, extra columns beside the PS ones).

**Submitted system (`$P2_RESULTS_DIR/v4b_submitted/`).** The 720 v4b items generated with the submitted inference
command for `final` and `voice_gain_baseline` (`scripts/run_inference.sh --batch`, automatic enrollment transcript,
loudness stage, smooth join) and with the frozen PS baseline command for `zero_shot` (`scripts/run_baseline.sh --batch`:
automatic transcript of the original enrollment as the prompt text), all scored with the same scorer as
`<system>_submitted`; optionally compared with the per-item scores of the final system before the prompt-text fix:
one command, `bash scripts/run_evaluation.sh submitted all OUT_DIR [--earlier final_previous=CSV]` (generation is
skipped for a system whose 720 WAVs already exist in `OUT_DIR/<system>/audio`; on a cluster run the slices in parallel
with `submitted score SYSTEM J NJ`, then `submitted report ...`). It writes `means_ci.csv`, `paired.csv`,
`per_pair.csv`, `voice_gain.csv` and `REPORT.md`. `submitted check` recomputes every mean, n and paired difference of
the tables from the per-item details. With `P2_EVAL_DENOISED_DIR` set (a folder of the denoised enrollments,
`<file id>.wav` as inference step 0 names them), the scorer adds WavLM-SV and ECAPA against the DENOISED enrollment
(`sim_den`, `ecapa_den`) beside the PS columns: a lower PS similarity with an unchanged `sim_den` means the output lost
the enrollment's recording channel, not its voice.

### Part 4 evaluator on the Part 2 outputs

The Hindi and Tamil items of v4b scored with every measure of the team's Part 4 evaluator, run unchanged from
`P2_PART4_CODE` (default `../part4`) with its environments (`P2_PART4_PYTHON`, `P2_PRON_PYTHON`,
`P2_PART4_DELIVERY_PYTHON`): naturalness `e31_raw` (headline) and `e52` (with the item's UTMOSv2 as its auxiliary
input), speaker similarity `campp_ecapa` (+ `p_same` / verdict) against the original enrollment, pronunciation (Hindi
option C, Tamil P6; Tamil option C as a second column), the three declared Part 4 baselines (UTMOS22, WavLM-SV cosine,
IndicConformer GOP), and the optional `delivery` and `conversational` tools (`src/evaluation/part4_metrics.py` lists
every command). Naturalness values are predicted MOS, not human MOS. Items CSV per system: `key, lang, text,
enrollment` + `path` (or an audio folder of `<safe(key)>.wav`) + optional `utmos`.

```bash
E="bash scripts/run_evaluation.sh part4"
for S in final_submitted voice_gain_baseline_submitted zero_shot final_previous; do
  $E prep $S <items CSV of S> [<audio folder of S>]                 # Hindi / Tamil items + UTMOSv2 (GPU)
  for J in $(seq 0 5); do $E score $S $J 6; done                     # GPU, one slice per GPU in parallel
done
P2_PART4_LABELS=<labels.json> $E report final_submitted,voice_gain_baseline_submitted,zero_shot,final_previous \
  zero_shot,final_previous,voice_gain_baseline_submitted             # CPU: <P2_RESULTS_DIR>/part4: SUMMARY.md, summary.csv, <system>/per_item.csv
```

Without internet, `python -m src.evaluation.part4_metrics cache` (with
`P2_PART4_HF_CACHE`, `P2_PART4_TORCH_HOME`) builds the model cache from local folders under `P2_MODELS_DIR`.

### Optional directions

Measured with the shipped final system (round-2 GOP-loss adapter) on 2026-12-02. Result: pace control is supported; conversational delivery and pitch-only question marking are not (details and limits in `results/optional/REPORT.md`).

Three of the PS's optional Part 2 directions, measured with automatic measures only (`src/evaluation/optional_claims.py`;
sentence set in `src/evaluation/optional_sentences.py`). CER / WavLM-SV come from `part2_score measure --no-real`; pace,
final pitch rise and P(conversational) from the Part 4 evaluator's `delivery` and `conversational` tools, run unchanged
from `P2_PART4_CODE` (default `../part4`) with `P2_PART4_DELIVERY_PYTHON` / `P2_PART4_PYTHON` (its environments).
Pace control is the inference option `--speed` (`src.inference.cli`; default 1.0 = the evaluated system, outputs
byte-identical to runs without the option).

```bash
E="bash scripts/run_evaluation.sh"; D=optional_items; S=optional_scores           # D, S: any folders
$E optional items --v4b <v4b items CSV> --out $D        # sentences.csv + generation / scoring CSVs (CPU)
# claim 1, conversational from narration (existing v4b outputs; NAME=folder of <safe(key)>.wav, one --system each):
for W in delivery conversational; do $E optional measure --items $D/score_c1.csv --out $S --what $W \
  --system c1_final=<final> --system c1_zero_shot=<zero-shot>; done
$E ps_score measure --items $D/score_c1.csv --out $S --no-real --system c1_final=<final> ...      # same systems
# claim 2, pitch-only questions + particles: generate, then measure
for F in $D/c2_final_*.csv; do python -m src.inference.cli --batch $F --out-dir out/c2_final; done
for F in $D/c2_zs_*.csv;    do python -m src.inference.baseline_cli --batch $F --out-dir out/c2_zs; done
for W in delivery; do $E optional measure --items $D/score_c2.csv --out $S --what $W \
  --system c2_final=out/c2_final --system c2_zero_shot=out/c2_zs; done
$E ps_score measure --items $D/score_c2.csv --out $S --no-real --system c2_final=out/c2_final --system c2_zero_shot=out/c2_zs
# claim 3, pace control: three speeds, then measure
for V in 0.8 1.0 1.25; do for F in $D/c3_*.csv; do
  python -m src.inference.cli --batch $F --out-dir out/c3/speed_$V --speed $V; done; done
$E optional measure --items $D/score_c3.csv --out $S --what delivery \
  --system c3_s0.8=out/c3/speed_0.8 --system c3_s1.0=out/c3/speed_1.0 --system c3_s1.25=out/c3/speed_1.25
$E ps_score measure --items $D/score_c3.csv --out $S --no-real --system c3_s0.8=out/c3/speed_0.8 ...   # same systems
$E optional report --scores $S                           # $P2_RESULTS_DIR/optional/{REPORT.md, tables.md, per_item_c*.csv}
```

Every `measure` takes `--part J --parts N` (run the slices in parallel, one GPU each). `optional items` writes the
sentence set to `$P2_RESULTS_DIR/optional/sentences.csv`; `optional report` writes `tables.md` and the
per-item tables next to it (`REPORT.md` there is written by hand from `tables.md`).

**Emotion (optional, not in the submitted system): `experiments/31_emotion_lora_ea4/`.** An emotion LoRA plus the
Joint B1 conditioner and prosody planner, trained on top of the frozen final generator. It reads a sentence in the
enrolled voice with a neutral, happy, angry or sad tag (Hindi, Tamil and English). The 72-pair emotion panel measured
it automatically; there was no listening test. With EA4B (predicted mode), the independent emotion2vec+ recogniser
names the requested emotion in 50 % of pairs, against 17 % for zero-shot OmniVoice, at ECAPA -0.04 and with CER no
worse. Weights: root `large_files.tsv` (`python fetch_large_files.py --only part2/experiments/31_emotion_lora_ea4/`).
The folder's README covers the training, results, caveats, loading and licences.

## Seeds

Every entry point calls `include.seeding.seed_everything(seed)` (Python, NumPy, torch, CUDA, PYTHONHASHSEED for
subprocesses; seed = `P2_SEED` or 42, `--seed` overrides). `--seed` sets the global seed only; the item seeds
`seed_for(key)` always use `P2_SEED`. cuDNN determinism flags are NOT set by default (the results were produced
without them), so a regeneration on other hardware or library builds is not guaranteed to be bit-identical: the
locked outputs are the ones generated by the frozen command, verified by the SHA-256 in `outputs_hash.txt`. OmniVoice
samples token positions with Gumbel noise (its package defaults in OmniVoice 0.2.1, which our code does not override:
position_temperature 5.0, class_temperature 0, guidance_scale 2.0, t_shift 0.1), so a last-bit difference on other
hardware can change the audio audibly, not only numerically. Training is not bit-reproducible either: it uses TF32,
bf16 autocast and kernels with nondeterministic atomics (CTC and embedding backward).

To regenerate outputs: start from an EMPTY `P2_WORK_DIR` (steps 0-4 reuse cached denoised / processed enrollments,
transcripts, conversions and prompts keyed by the enrollment, not by the code version or seed), leave `P2_SEED` unset
and do not pass `--seed` (both stay 42; the released seed is used only for the item selection and the bootstrap).
A resumed training run (`--resume`) restores the weights and optimiser but not the data order or the RNG states (the
trainers print this); for a faithful re-run, train each stage uninterrupted with `run_training.sh`.

- **Inference:** generation uses `torch.manual_seed(seed_for(key) + i)` per chunk; the room tone of join i uses
  `seed_for(key) + i`; each Seed-VC conversion is preceded by `seed_everything(seed)`.
- **Training:** selection 0, Bhojpuri caps 0 (dev speakers 0), long targets 0, prompts 0, pairs 0, bank k-means 0
  (guard trials 42, hash orders "42|..."), GOP recogniser 0, OmniVoice 42 (config `seed`), Seed-VC 0 (config
  `train.seed`); seeded-only stages (no random draw) use 0.
- **Evaluation:** generation seed per item = `seed_for(key)` (+ chunk index inside the pipeline); UTMOSv2 seeded
  with 42 once per scoring process (it draws random crops from NumPy's global state, so a clip's UTMOSv2 value
  depends on its position in its shard: reproduce exactly with the same shard layout; UTMOSv2 is an extra measure,
  not a PS one; the bank's UTMOS floor was computed the same way and the shipped bank is hashed); bootstrap seed `P2_BOOTSTRAP_SEED` (default 0 = the value used for every reported number);
  v4 sentence / speaker draw `default_rng(4)`, Bhojpuri sentences `sha256("0|bho_sent|clip_id")`, test-set enrollees
  `default_rng(0)`.

## Checks and tests

- **Unit tests:** `bash scripts/run_tests.sh`, or `python -m tests.test_include`, `tests.test_inference`,
  `tests.test_training`, `tests.test_evaluation`, `tests.test_ps_score`, `tests.test_denoise` (CPU only, no model files, no datasets: synthetic signals and tables;
  they also run under pytest). They cover the PS normalisation and CER, seeds, audio helpers and configuration; text
  chunking, alignment, the smooth join, the loudness stages, donor ranking, the subprocess wrappers and the batch
  reader, the output-lock and Part 1 voice item builders (one team's set in the items / speakers / answers layout, relative paths, Appendix A
  selection); clip selection, alt text, the Bhojpuri join, bank candidates and selection, cleaning, pairs, Seed-VC data,
  the GOP recogniser's text handling and every training config; and the evaluation's bootstrap (including the PS worked
  example), segmentation, sentence choice and aggregation.
- **Donor-match check:** `bash scripts/check_donor_match.sh --shards-dir S --results-dir R` recomputes the picks of a
  reference run with this code and bank and compares donor id and score item by item (`--reprocess` also re-runs steps
  0-1).
- **Bank check:** `bash scripts/check_bank_match.sh [--select] [--system S]` rebuilds the candidate rows (and, with
  `--select`, the selection from stored scores) and compares them row by row with the system's shipped `bank.parquet`.

## Code tree

Every command is run from the repository root (the scripts in `scripts/` go there themselves): Python modules as
`python -m src.<area>.<module>`, shell runners as `bash scripts/<script>.sh`.

| Path | What it holds |
|---|---|
| `README.md` | this file |
| `requirements.txt`, `requirements-denoise.txt`, `requirements-seedvc.txt` | the three environments (pinned) |
| `data_manifest.csv` | every data source, its licence, revision and hours used |
| `NOTICE` | licences of the shipped weights and banks; attributions and notices the third-party licences require |
| `fetch_large_files.py`, `large_files.tsv` | download + SHA-256 check of `large/` |
| `include/` | shared code: `config.py` (every location, model revision and pipeline constant), `seeding.py`, `audio.py`, `text.py` (PS normalisation, keys, seeds), `cer.py`, `models.py` (ECAPA / WavLM, Whisper, word timestamps, UTMOSv2), `omnivoice_prompts.py` (language prompt vectors), `seedvc_content.py` (Seed-VC content encoder) |
| `src/inference/` | steps 0-6 (table above), `pipeline.py`, `cli.py`, `select_donors.py`; output lock: `prepare_inputs.py`, `baseline_cli.py`, `check_outputs.py`, `prepare_part1_voice.py`; `nogit/` and `seedvc_stubs/` (import stand-ins) |
| `src/training/` | `settings.py` (every training setting), `common.py`, `models.py`, and one package per stage group: `data/`, `bank/`, `pairs/`, `tokens/`, `cleaning/`, `gop/`, `omnivoice/`, `seedvc/`; `configs/` (the shipped runs) |
| `src/evaluation/` | `settings.py`, `evalset.py`, `generate.py`, `score.py`, `segment.py`, `asr.py`, `merge.py`, `bootstrap.py`, `report.py`, `testsets.py`, `part2_score.py`, `submitted.py`, `part4_metrics.py`, `optional_claims.py`, `optional_sentences.py`, `overall_results.py` |
| `scripts/` | every shell runner (Quick start): setup, downloads, inference, training stages, evaluation stages, tests, checks; `_common.sh` is their shared helper |
| `tools/` | `download_models.py`, `make_large_files_tsv.py`, `freeze_hashes.py` (the Part 2 block of freeze.txt), `check_donor_match.py`, `check_bank_match.py` |
| `tests/` | CPU unit tests |
| `experiments/` | everything tried on the way that is not in the final pipeline, indexed in `experiments/README.md` |
| `large/`, `models/`, `third_party/`, `work/` | not in git: large files, public checkpoints, public code, outputs (`results/` and `RESULTS.md`, the aggregate evaluation tables, are tracked) |
