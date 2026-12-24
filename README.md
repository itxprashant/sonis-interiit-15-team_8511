# SONIS: Speech from Open models for Native Indian Speakers

**Inter IIT Tech Meet 15.0 · Track 1 (Rime — "Voice for how India actually talks") · Team 8511 · IIT Delhi**

[Technical Report (`report.pdf`)](report.pdf) · [Demo Video (`demo.mp4`)](demo.mp4) · [Freeze Record (`freeze.txt`)](freeze.txt) · [Data Manifest (`data_manifest.csv`)](data_manifest.csv)

SONIS is a four-part Indian voice-agent stack built entirely from open models. It takes spontaneous low-resource speech to clean training pairs, clones a user's voice across languages from a 30-second recording, normalizes mixed-script replies into spoken words without an LLM rewrite, and evaluates Hindi and Tamil TTS without exploiting recording-channel shortcuts.

> **Frozen submission commit:** `9c553884f75f59018a53600bf26180bae001f42f` (tree `53ce9a3933dae761b3a25affc08e2d43693d14dc`) is preserved unchanged in git history (the exact source of the submitted `code.zip`). This commit adds `report.pdf`, `demo.mp4`, and this updated `README.md`.

---

## System Overview

| Part | Folder | What it does |
|---|---|---|
| **1. Data Pipeline** | [`part1/`](part1/README.md) | Filters and transcribes Vaani's 489.9 h of spontaneous Bhojpuri speech (only 26.6 h human-transcribed) into **202,497 audio–text pairs (374.3 h)** — 15× the baseline recipe's 24.2 h — keeping ≥93% of speakers. Also runs on Chhattisgarhi, Magahi, and Maithili. |
| **2. Cross-Lingual Voice Cloning** | [`part2/`](part2/README.md) | Clones a 30 s enrollment into Hindi, Tamil, Indian English, and Bhojpuri by pairing real enrollee speech with nearest-donor native speech converted via fine-tuned Seed-VC, rendered by OmniVoice with LoRA + per-language deep soft prompts (plus optional emotion tagging). |
| **3. Mixed-Script Text Normalization** *(lead)* | [`part3/`](part3/README.md) | *"Models parse, rules write."* A LoRA tagger on frozen MuRIL-large (sharing the encoder with spelling-ranker and short-form adapters) tags every number, code, abbreviation, and name; deterministic Starlark rule books write the spoken words. A bounded Gemma 4 E4B fallback runs only on unparseable spans. Includes **LangGen** for compiling rule books of new languages. |
| **4. TTS Evaluator** | [`part4/`](part4/README.md) | Scores Hindi and Tamil TTS for naturalness (`e31_raw` with NAP on MMS-300m), speaker similarity (`campp_ecapa` with symmetric AS-norm), and pronunciation (LM-free contrast-specific CTC GOP). |

### Example (Part 3)

Given a clinic reply mixing Hindi and English:

> *"Doctor Meera ne aapko Paracetamol 500 mg din mein 3 baar … lene ko kaha hai. Bukhaar 101.5°F se zyada ho to turant clinic aayein."*

The prompted-LLM baseline (Sarvam-M) rewrote the temperature as *"one hundred and fifteen degrees"*. SONIS rendered it as *"साढ़े एक सौ एक डिग्री फ़ारेनहाइट"* (one hundred and one and a half degrees Fahrenheit) in **74 ms**, deterministically, and both were spoken in the same cloned voice.

---

## Headline Results

All numbers are from [`report.pdf`](report.pdf) and the frozen end-term evaluation.

### Part 3 — Mixed-Script Text Normalization *(lead contribution)*

| Metric | SONIS | Baseline (Sarvam-M) | Notes |
|---|---:|---:|---|
| Official facts read right, text (`eval`, 50 replies) | **93.0%** | 76.6% | +16.4 pts [95% CI: +9.3, +24.2] |
| Official facts, heard (IndicConformer, `eval`) | **90.3%** | 73.0% | +17.3 pts [+8.7, +25.8] |
| Official facts, heard (Whisper, `eval`) | **79.5%** | 70.2% | Whisper writes digits the matcher skips |
| Facts & names, closed-model text judge (`eval`, 145 items) | **98.3%** | 67.1% | Right language & script: **96.0%** vs 78.0% |
| Exact match vs accepted lists (names included, `eval`) | **65.8%** | 39.5% | Deterministic across runs (baseline varied on 6–9/50) |
| Internal set, text (`internal`, 3,090 replies) | **90.7%** | 62.0% | +28.7 pts [+26.9, +30.6] |
| Internal set, heard (IndicConformer) | **87.1%** | 62.5% | +24.6 pts [+22.7, +26.5] |
| Single-reply latency, median / p90 (A100, `eval`) | **19.8 / 106.7 ms** | 2,311 / 3,972 ms | **117× faster** at median (37× at p90) |

- **One encoder, four LoRA adapters:** MuRIL-large (1.16 GB total) hosts the CRF tagger, spelling ranker, and two short-form disambiguation adapters.
- **Short-form reader:** Raises 9 ambiguous-form classes (`Dr`, `25m`, `2/3`, `5th`, …) from 73.4% to **95.1%** on 5,536 Qwen3.8-27B replies.
- **Bounded fallback engine:** Gemma 4 E4B with custom Triton kernels, CUDA graphs, and XGrammar cuts span latency from 74.0 ms to **19.5 ms** (cold start 238 s → 3.7 s) while forbidding digits or wrong scripts.
- **LangGen:** Compiles Starlark rule books from value-checked votes of open models (`Sarvam-M`, `Gemma 4 E4B/31B`, `Qwen3.8-27B`, `DeepSeek-V3.2`).

### Part 1 — Vaani Speech Data Pipeline

| Language | Pool → Manifest (h) | vs Baseline Recipe | Conf. Threshold | Test WER (raw → ByT5) |
|---|---:|---:|---:|---:|
| **Bhojpuri** *(primary)* | 489.9 → **374.3** (202,497 pairs) | **15×** | −0.280 | 0.341 → **0.301** |
| Chhattisgarhi | 406.5 → **336.5** | 20× | −0.382 | 0.453 → **0.388** |
| Magahi | 110.9 → **71.1** | 13× | −0.382 | 0.284 → **0.273** |
| Maithili | 465.5 → **353.8** | 19× | −0.215 | 0.479 → **0.283** |

- **Bhojpuri ablations:** Confidence filter cuts kept-clip CER 0.127 → **0.119** (removed clips: 0.247); two-pass Gemma-4-31B-it romanization cuts CER vs human text 0.217 → **0.139**; best-of-10 beams cuts WER by 0.45 pts; amplitude normalization cuts WER by 0.16 pts on quiet clips (gain ≥ 6 dB).
- **Voice-gain vs baseline manifest (360 Bhojpuri items):** Holds WavLM-SV (0.953 vs 0.952), Whisper CER (0.199 vs 0.198), `indic-transcribe-core` CER (0.135 vs 0.138), and UTMOSv2 (2.63 vs 2.61), while cutting severe failures (CER > 0.5) from 1.1% to **0.3%**.

### Part 2 — Cross-Lingual Voice Cloning

- **Bhojpuri (720 held-out items):** Whisper CER **0.199** vs **0.224** zero-shot OmniVoice.
- **Held-out multilingual (1,000 items):** Whisper CER **0.063** vs 0.086 · main-ASR CER **0.010** vs 0.029 · WavLM-SV **0.965** vs 0.952 · UTMOSv2 **2.78** vs 2.62.
- **Official released test (75 items):** Similarity **2.000/2** vs 2.000/2 · Intelligibility **1.495/1.5** vs 1.468/1.5.
- **Method:** DeepFilterNet3 denoising → language-centred ECAPA-TDNN nearest-donor retrieval (3.4% EER vs 10.8% WavLM-SV) → fine-tuned Seed-VC → joined prompt (≤7.5 s real + 0.3 s silence + ≤7.5 s converted native) → OmniVoice LoRA + per-language deep soft prompts with straight-through CTC GOP loss (merged at β = 0.75).
- **Optional emotion tagging (`happy`, `angry`, `sad`):** Custom WavLM-large emotion judge (AUC 0.833 vs 0.746 for `emotion2vec+`), neutral Indian-voice anchoring, generation-time CFG dial, and delivery planner.

### Part 4 — Language-Robust TTS Evaluator

| Criterion | Metric | SONIS | Public Baseline |
|---|---|---:|---:|
| Naturalness (`e31_raw`) | Mean Real > TTS AUC (4 unseen corpora) | **0.91** | 0.15 (UTMOS22) |
| Naturalness (`e31_raw`) | GEN general score | **0.709** | 0.412 (UTMOS22) |
| Speaker Similarity (`campp_ecapa`) | Cross-recording Top-1 (296 speakers) | **85.6%** | 42.8% (WavLM-SV) |
| Speaker Similarity (`campp_ecapa`) | EER (296 speakers) | **1.94%** | 7.19% (WavLM-SV) |
| Pronunciation (Hindi) | Blind listener Spearman ρ (100 clips) | **+0.22** | −0.04 (worst-sound) / +0.05 (baseline) |
| Pronunciation (Minimal Pairs) | FLEURS Word ID AUC (Hi / Ta) | **0.970 / 0.901** | 0.970 / 0.912 |

---

## Key Limitations

- **Part 1:** ByT5 corrector is evaluated only on Vaani's held-out speakers (2,405 Bhojpuri clips). Denoising (DeepFilterNet2) hurt ASR WER on noisy clips, so manifests ship original audio.
- **Part 2:** On the 75-item official released test, both SONIS and zero-shot OmniVoice saturate similarity (2.000/2), and the intelligibility difference is within sampling noise.
- **Part 3:** Rare surface forms without rule-book coverage (e.g. feet and inches like `4'10"`, fractional hours like `1 3/4 மணி`) still fall through. Official verdicts rely on organisers' listening tests.
- **Part 4:** Legacy Blizzard 2015 system ranking remains inverted under `e31_raw`, and 20–28 dB noise still lifts Hindi TTS scores by 0.34 SD.

---

## Repository Layout

```
.
├── README.md                        this file
├── report.pdf                       full technical report (SONIS, Team 8511)
├── demo.mp4                         end-term demonstration video
├── requirements.txt                 index of the per-part pinned environments
├── pipeline_manifest.csv            Part 1 (Bhojpuri): final pipeline manifest
├── baseline_pipeline_manifest.csv   Part 1 (Bhojpuri): PS baseline manifest
├── freeze.txt                       frozen commit, checkpoint SHA-256s, commands & seeds
├── data_manifest.csv                combined data & model manifest across Parts 1–4
├── large_files.tsv                  files stored in S3 (path, bytes, SHA-256, object version)
├── fetch_large_files.py             restores those files and verifies their SHA-256
├── setup_all.sh                     idempotent end-to-end setup script
├── part1/                           Part 1: Vaani pool -> clean text–audio pairs
├── part2/                           Part 2: Higgs Audio 2 Cross-Lingual Voice Cloning
├── part3/                           Part 3: mixed-script text normalization & LangGen
├── part3_baseline_prompt.txt        Part 3: frozen Appendix C baseline prompt
└── part4/                           Part 4: Hindi/Tamil TTS evaluator and baselines
```

`pipeline_manifest.csv` and `baseline_pipeline_manifest.csv` at the top level are byte-identical copies of `part1/manifests/bhojpuri/`; their SHA-256s are recorded in `freeze.txt`.

---

## One Command Per Part

Commands start at the repository root (the folder that holds `part1/` ... `part4/`): `cd partN && ...` runs in that part's folder, a command with `partN/...` paths runs from the root itself. Each runs in its part's environment ([`requirements.txt`](requirements.txt)).

| Part | Headline result | Command |
|---|---|---|
| 1 | the two manifests (pipeline and PS baseline) | `cd part1 && bash src/run_language.sh Bhojpuri` |
| 1 | the 200 + 200 pairs for the precision check | `cd part1 && python -m src.post_asr.sample_pairs --language Bhojpuri --seed <released seed>` |
| 1 | Part 1's share of `outputs.zip`: sampled pairs & WAVs in `outputs/part1/` | `cd part1 && python -m src.post_asr.fetch_audio --language Bhojpuri && python -m src.post_asr.pack_outputs --language Bhojpuri --seed <released seed>` |
| 1 | 30 held-out sentences read by system and voice-gain baseline (`outputs/part1/voice/`) | `bash part2/scripts/prepare_part1_voice.sh ...`, then `run_inference.sh` with `--system final` and `--system voice_gain_baseline` and `check_outputs.sh` (from repo root; `part2/README.md`) |
| 2 | speech for an items CSV (`--system voice_gain_baseline` for Part 1 voice-gain baseline) | `cd part2 && bash scripts/run_inference.sh --batch items.csv --out-dir out/` |
| 2 | trained weights and donor banks (one per system) | `cd part2 && bash scripts/run_training.sh all` |
| 2 | evaluation report `results/v4b_submitted/REPORT.md` | `cd part2 && bash scripts/run_evaluation.sh submitted all OUT_DIR` |
| 2 | Part 2 outputs and PS points with 95% CIs on released items | `bash part2/scripts/reproduce_ps_points.sh --inputs <released>/part2 --answers <released>/part2 --seed <released seed> --own-team 8511` |
| 3 | end-term outputs: ours + Appendix C baseline spoken by Part 2's final system | See [`part3/eval/runner/README.md`](part3/eval/runner/README.md) (`--pick-speaker`, then `eval/jobs/generate.sh`, then `--check`) |
| 3 | benchmark: final system, baseline, and rules-only control | `cd part3 && eval/jobs/run.sh full` (GPU cluster, [`part3/eval/RUNBOOK.md`](part3/eval/RUNBOOK.md)); without a GPU, the FAKE bench in [`part3/README.md`](part3/README.md) |
| 4 | system and baseline scores on released inputs | `cd part4 && .venv/bin/python -m scoring.pool_manifests --inputs <released>/part4 --own_team 8511 --out ../scratch/part4/manifest.csv && P4_CODE_COMMIT=<freeze commit> bash jobs/run_outputs.sh ../scratch/part4/manifest.csv <released seed>` |
| 4 | Part 4 measures once answers are out | `cd part4 && .venv/bin/python -m scoring.part4_score --seed <released seed> --set <team>=<released>/part4/<team> --scores system=../outputs/part4/system/part4_scores.csv --scores baseline=../outputs/part4/baseline/part4_baseline_scores.csv --out ../scratch/part4/measures` |

---

## Setup and Weights

**One command for everything (Linux):** `bash setup_all.sh` sets up each part's environments, downloads pinned public models (`hf auth login` first for gated ones), fetches our large files from S3 (SHA-256 verified), and runs verification checks. Use `--parts 2,4` to select parts, `--check` to verify only, or `--help` for options. Every step is idempotent and logs to `scratch/setup/`; afterwards `source env_setup.sh` exports environment variables.

Per part:

- **Part 1:** `cd part1 && bash scripts/setup_env.sh` (Python 3.13, `part1/requirements.txt`), then `python tools/download.py models` and `python tools/download.py vaani Bhojpuri`. Four trained ByT5 correctors (1.2 GB each) are restored via `python fetch_large_files.py`.
- **Part 2:** `cd part2 && bash scripts/setup_envs.sh` (main & Seed-VC on Python 3.13, DeepFilterNet on Python 3.10), `bash scripts/download.sh` for pinned public checkpoints, and `cd part2 && python fetch_large_files.py` for trained weights and donor banks (25,471 files, 9.2 GB).
- **Part 3:** `cd part3 && python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements/part3-eval.txt && pip install -e ".[dev]"` (Python 3.13; baseline vLLM uses Python 3.10, `part3/requirements/part3-vllm.txt`). Run `python fetch_large_files.py` from repo root for trained adapters and shared MuRIL-large, and `.venv/bin/python -m eval.release.download_models --dest models --env-out cluster.env` for public models (`--with-baseline` for Sarvam-M). See [`part3/eval/release/weights.md`](part3/eval/release/weights.md).
- **Part 4:** `cd part4 && bash jobs/setup_envs.sh --prefetch` (core `part4/requirements.txt` and pronunciation `part4/pronunciation/requirements.txt`). Trained naturalness and speaker-similarity weights ship directly in `part4/models/` and `part4/speaker_similarity/models/`.

---

## Large Files (S3)

Files exceeding GitHub's 100 MiB limit and bulky model weights are hosted in the publicly readable S3 bucket `rime-weights` (`ap-south-1`), pinned by object version and SHA-256:

```bash
python fetch_large_files.py            # download missing files (Part 1, Part 3) and verify SHA-256
python fetch_large_files.py --check    # verify only
cd part2 && python fetch_large_files.py  # Part 2 trained weights & donor banks (9.2 GB)
```

`large_files.tsv` (93 files) holds:
- **Part 1:** Four ByT5 correctors (`part1/weights/byt5_<lang>/byt5_best/model.safetensors`, 1.2 GB each) and `part1/manifests/maithili/pipeline_manifest_full.csv` (Bhojpuri manifests are all in git).
- **Part 3:** Shipped spelling ranker adapter (`spell_freq`, 6.3 MB), LoRA tagger (`tagger_lora_large.pt`, 150 MB), shared `muril-large-cased` weights (1.01 GB), short-form reader large files (`sense_lora_large_2`, 75 MB), and earlier checkpoints (`tagger_v7_C8L`, `tagger_v7_C3`, `sense_lora_large`, `sense_lora`).
- **Part 2 (optional emotion research):** `part2/experiments/31_emotion_lora_ea4/weights/` (not fetched by `setup_all.sh`; pass `--only part2/experiments/31_emotion_lora_ea4/`).

---

## Licences and Attribution

Each part documents its shipped assets, licences, and required notices:
- Part 1: [`part1/README.md`](part1/README.md), [`part1/weights/README.md`](part1/weights/README.md), [`part1/data_manifest.csv`](part1/data_manifest.csv), `part1/LICENSES/`
- Part 2: [`part2/NOTICE`](part2/NOTICE), [`part2/data_manifest.csv`](part2/data_manifest.csv), `part2/LICENSES/`
- Part 3: [`part3/NOTICE`](part3/NOTICE), [`part3/eval/release/weights.md`](part3/eval/release/weights.md), [`part3/docs/release/data_manifest_part3.csv`](part3/docs/release/data_manifest_part3.csv), `part3/LICENSES/`
- Part 4: [`part4/README.md`](part4/README.md) (section 6), [`part4/data_manifest.csv`](part4/data_manifest.csv), `part4/LICENSES/`

Key upstream attributions:
- Built with `indic-transcribe-core` and `indic-transcribe-flex` from Bodhan AI / AI4Bharat (Indic Open Model License v1.0). Part 1 ByT5 correctors and Part 2's OmniVoice adapter and GOP recognizer are Derivatives made available under that licence.
- Built with Higgs Materials licensed from Boson AI USA, Inc. (All Rights Reserved) and Meta Llama 3 licensed under the Meta Llama 3 Community License (Copyright Meta Platforms, Inc., All Rights Reserved). Models trained with OmniVoice's Higgs Audio 2 tokenizer are named *"Higgs Audio 2 ..."* ([`part2/NOTICE`](part2/NOTICE), [`part4/README.md`](part4/README.md)).
- Seed-VC checkpoints and code are GPL-3.0 (`part2/LICENSES/GPL-3.0.txt`); OmniVoice adapters, GOP recognizers, optional emotion weights, and Part 4 trained weights are non-commercial (CC-BY-NC); donor banks and Part 1 manifests carry CC-BY-4.0 data (including Vaani) with attribution.

---

*Submitted by Team 8511, IIT Delhi — Inter IIT Tech Meet 15.0 (Rime Track 1).*
