# Track 1 final submission: code

The code of the frozen system and its baselines, one folder per part. This repository is the source of `code.zip`;
`freeze.txt` records the frozen commit, every checkpoint hash and the exact commands and seeds.

```
.
├── README.md                        this file
├── requirements.txt                 index of the per-part pinned environments (they pin different versions)
├── pipeline_manifest.csv            Part 1 (Bhojpuri): the pipeline manifest, complete and unchanged
├── baseline_pipeline_manifest.csv   Part 1 (Bhojpuri): the PS baseline manifest, complete and unchanged
├── freeze.txt                       commit, checkpoint SHA-256s, commands and seeds of every part (submitted at the freeze)
├── large_files.tsv                  files too large for git, kept in S3 (path, bytes, SHA-256, object version)
├── fetch_large_files.py             restores those files and checks their SHA-256
├── part1/                           Part 1: Vaani pool -> clean text-audio pairs (README.md there)
├── part2/                           Part 2: Higgs Audio 2 Cross-Lingual Voice Cloning (README.md there)
├── part3/                           Part 3: reading agent replies aloud: the system, its evaluation and every experiment behind it (README.md there)
├── part3_baseline_prompt.txt        Part 3: the frozen baseline prompt (Appendix C), a byte copy of part3/eval/runner/appendix_c.txt
└── part4/                           Part 4: Hindi/Tamil TTS evaluator and its baselines (README.md there)
```

## One command per part

Commands start at the repository root (the folder that holds `part1/` ... `part4/`): `cd partN && ...` runs in that part's
folder, a command with `partN/...` paths runs from the root itself. Each runs in its part's environment (`requirements.txt` below).

| Part | Headline result | Command |
|---|---|---|
| 1 | the two manifests (pipeline and PS baseline) | `cd part1 && bash src/run_language.sh Bhojpuri` |
| 1 | the 200 + 200 pairs for the precision check | `cd part1 && python -m src.post_asr.sample_pairs --language Bhojpuri --seed <released seed>` |
| 1 | Part 1's share of `outputs.zip`: those pairs and their WAVs (at most 400: a clip in both samples is copied once) in `outputs/part1/` | `cd part1 && python -m src.post_asr.fetch_audio --language Bhojpuri && python -m src.post_asr.pack_outputs --language Bhojpuri --seed <released seed>` |
| 1 | the 30 held-out sentences read by the system and by the voice-gain baseline, in `outputs/part1/voice/` | `bash part2/scripts/prepare_part1_voice.sh ...`, then `run_inference.sh` with `--system final` and `--system voice_gain_baseline` and `check_outputs.sh` (from the repository root; `part2/README.md` "Part 1 voice outputs") |
| 2 | speech for an items CSV, final system (`--system voice_gain_baseline`: the Part 1 voice-gain baseline) | `cd part2 && bash scripts/run_inference.sh --batch items.csv --out-dir out/` |
| 2 | the trained weights and the donor banks (one per system) | `cd part2 && bash scripts/run_training.sh all` |
| 2 | the evaluation report `results/v4b_submitted/REPORT.md` (final vs the PS baseline, voice gain) | `cd part2 && bash scripts/run_evaluation.sh submitted all OUT_DIR` |
| 2 | the Part 2 outputs (system + baseline) and the PS Part 2 points with 95 % CIs on the released items, once the answers are out | `bash part2/scripts/reproduce_ps_points.sh --inputs <released>/part2 --answers <released>/part2 --seed <released seed> --own-team 8511` (from the repository root; the steps one by one: `part2/README.md` "Output lock", "PS points on the locked outputs") |
| 3 | the end-term outputs: our system and the Appendix C baseline on the released replies, spoken by Part 2's final system | first `cd part3 && python -m eval.runner.generate --pick-speaker --seed <released seed> --speakers <released speaker ids> --exclude-team 8511` (the pooled speaker whose enrollment goes in the prompt folder), then `cd part3 && submit -P <project> -o <log> -e <log> -v INPUTS=<released folder: one folder per team>,SEED=<released seed>,EXCLUDE_TEAM=8511,SPEAKERS=<released speaker ids>,SPEAKER_ID=<the pick>,PROMPT_DIR=<prompt folder>,OUT=<dir>,CODE_COMMIT=<the commit at the top of freeze.txt>,SYSTEM=both eval/jobs/generate.sh` (without batch: `JOB_WORKDIR=$PWD INPUTS=... bash eval/jobs/generate.sh`), then `python -m eval.runner.generate --out <dir> --check` (`part3/eval/runner/README.md`, "generate"; GPU cluster) |
| 3 | the benchmark: the final system, the baseline and the rules-only control on the eval sets | `cd part3 && eval/jobs/run.sh full` (GPU cluster, `part3/eval/RUNBOOK.md`; its `tts` stage speaks through Part 2's submitted inference, `part2/scripts/run_inference.sh --system final`, in the shipped reference voices, or in Part 2's dev enrollees when `P2C` in `part3/cluster.env` names Part 2's development folder, which is not part of this submission; base OmniVoice with `VARS="TTS_VOICE=omnivoice"`); without a GPU, the FAKE bench in `part3/README.md` |
| 4 | system and baseline scores on the released inputs, `outputs.zip` and its hash | `cd part4 && .venv/bin/python -m scoring.pool_manifests --inputs <released>/part4 --own_team 8511 --out ../scratch/part4/manifest.csv && P4_CODE_COMMIT=<freeze commit> bash jobs/run_outputs.sh ../scratch/part4/manifest.csv <released seed>` (Linux; the first step pools the other teams' sets and leaves ours out; `run_outputs.sh` runs `python -m scoring.make_part4_outputs`, README section 3.5 there) |
| 4 | the Part 4 measures once the answers are out | `cd part4 && .venv/bin/python -m scoring.part4_score --seed <released seed> --set <team>=<released>/part4/<team> [--set ... one per other team] --scores system=../outputs/part4/system/part4_scores.csv --scores baseline=../outputs/part4/baseline/part4_baseline_scores.csv --out ../scratch/part4/measures` (`part4/scoring/README.md`) |

`pipeline_manifest.csv` and `baseline_pipeline_manifest.csv` at the top level are byte-identical copies of
`part1/manifests/bhojpuri/`; their SHA-256s are in `freeze.txt`.

## `outputs.zip`

`outputs.zip` holds the outputs and nothing else, one folder per part under `outputs/` at the repository root. Working
files (items CSVs, reports, logs, run folders) go to `scratch/`. Both folders are git-ignored.

| Folder | What | Written by |
|---|---|---|
| `outputs/part1/` | the 200 + 200 sampled pairs and their WAVs | `cd part1 && python -m src.post_asr.fetch_audio --language Bhojpuri && python -m src.post_asr.pack_outputs --language Bhojpuri --seed <released seed>` |
| `outputs/part1/voice/final/`, `outputs/part1/voice/voice_gain_baseline/` | the 30 held-out sentences read by the system and by the voice-gain baseline | Part 2's `prepare_part1_voice.sh`, `run_inference.sh` and `check_outputs.sh`, from the root (`part2/README.md` "Part 1 voice outputs") |
| `outputs/part2/final/`, `outputs/part2/zero_shot/` | the system and the PS baseline on the released Part 2 inputs | `prepare_inputs.sh`, `run_inference.sh`, `run_baseline.sh` and `check_outputs.sh` of `part2/scripts/`, from the root (`part2/README.md` "Output lock") |
| `outputs/part3/` | `ours/` and `baseline/` (the WAVs), `manifest.csv`, `selection.json`, `generate_meta.json`, `baseline_completions.jsonl`, `part2_run.json` | Part 3's generate command (table above) with `OUT=../scratch/part3`, then copy exactly these into `outputs/part3/`. The run folder's `part2/` (copies of the pooled speaker's enrollment, Part 2's batch) and its logs stay in `scratch/` |
| `outputs/part4/system/`, `outputs/part4/baseline/` | the score CSVs of the system and the baselines, with their `run_info.json` | Part 4's command (table above) with an output folder in scratch, `P4_CODE_COMMIT=<freeze commit> bash jobs/run_outputs.sh ../scratch/part4/manifest.csv <released seed> ../scratch/part4_out`, then copy `../scratch/part4_out/part4/` to `outputs/part4/`. `run_outputs.sh` also writes a Part-4-only `outputs.zip` there, which must not go inside the team's |

Before packing, check that `outputs/` holds only these folders: no `outputs.zip`, `outputs_hash.txt`, items CSVs (Part 2's
commands write them to `scratch/part2/` and `scratch/part1_voice/`; they belong in `evaluation.zip`), reports or logs. The
packer refuses a `*.zip` or `outputs_hash.txt` inside `outputs/`, and leaves out only `logs/` folders and
`*.run_info.json`. Then, from the repository root:

```bash
mkdir -p scratch/pack/final
git archive --format=zip -o scratch/pack/final/code.zip <freeze commit>        # code.zip: every tracked file at that commit
python part4/tools/package_endterm.py build --no_code_zip --outputs_dir outputs --work_dir scratch/pack
#   -> scratch/pack/final/outputs.zip and scratch/pack/outputs_hash.txt (submitted at the outputs lock)
python part4/tools/package_endterm.py check --final_dir scratch/pack/final      # at the end-term, with the other files
```
- `<freeze commit>` is the commit named on the submitted `freeze.txt`'s commit line (with its tree hash). `code.zip` is
  that commit. The copy of `freeze.txt` inside it differs from the submitted one only in that line, because a commit
  cannot contain its own hash. The tree hash can be recomputed from `code.zip` alone: unzip, then
  `git init -q && git add -A -f && git write-tree`.
- `code.zip` comes from `git archive`, so ignored local files (weights restored by `fetch_large_files.py`, caches) never
  enter it, and every tracked file does. The packer's own code.zip rules drop `*.pt` checkpoints, which would lose the 12
  tracked `part3/weights/sense_lora/*/heads.pt`, hence `--no_code_zip`.
- `check` also requires `pipeline_manifest.csv`, `baseline_pipeline_manifest.csv` and `part3_baseline_prompt.txt` at the
  top of a team `code.zip`.

**Part 1's voice outputs** come from the released pools, not from our own test set: the released seed picks 30 of the
pooled held-out sentences of every team in Bhojpuri and one pooled Part 2 speaker of a team that does not work in
Bhojpuri (Appendix A). `part2/scripts/prepare_part1_voice.sh` makes that selection; Part 2's frozen inference then reads
the sentences with the system and with the voice-gain baseline into `outputs/part1/voice/`, next to the sampled pairs
(`part2/README.md` "Part 1 voice outputs").

## Setup and weights

**One command for everything:** `bash setup_all.sh` (from the repository root, Linux) runs the steps below for all four
parts in order: each part's environments, the pinned public models (`hf auth login` first, for the gated ones), our
large files from S3 (SHA-256 verified), then a verification (each part's large-file check, model check and tests).
`--parts 2,4` picks parts, `--check` only verifies, `--help` lists the options (CPU builds, inference-only models, the
Vaani pool, the Part 3 baseline LLM). Every step is idempotent and logs to `scratch/setup/`; at the end
`source env_setup.sh` exports the variables the commands below read. Per part, the same steps by hand:

- **Part 1:** `cd part1 && bash scripts/setup_env.sh` (Python 3.13, `part1/requirements.txt`; `part1/README.md`); the
  public models and the Vaani pool come from `python tools/download.py models` and `python tools/download.py vaani Bhojpuri`
  (`gemma` too, only to re-label romanization). The four trained ByT5 correctors (1.2 GB
  each) come from S3 with `python fetch_large_files.py` from the repository root (below; hashes in `freeze.txt`); every other file of
  `part1/weights/`, the romanization lexicons included, is in git.
- **Part 2:** `cd part2 && bash scripts/setup_envs.sh` builds its three environments (main and Seed-VC on Python 3.13,
  DeepFilterNet on Python 3.10; `requirements.txt` above), `bash scripts/download.sh` downloads every pinned public
  checkpoint and the pinned Seed-VC and UTMOSv2 code, and `python fetch_large_files.py` restores the trained weights
  and the donor banks over public HTTPS (`part2/README.md`).
- **Part 3:** `cd part3 && python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements/part3-eval.txt && pip install -e ".[dev]"`
  (Python 3.13; the baseline's vLLM server has its own Python 3.10 environment, `part3/requirements/part3-vllm.txt`; `part3/README.md`).
  The shipped spelling ranker's adapter (`part3/weights/spell_freq/`, 6.3 MB), the shipped tagger, a LoRA adapter
  (`part3/weights/tagger_lora_large/tagger_lora_large.pt`, 150 MB), the shared MuRIL-large
  it and the short-form reader sit on (`part3/weights/muril-large-cased/model.safetensors`, 1.01 GB), the large files of the
  shipped short-form reader (`part3/weights/sense_lora_large_2/`: two LoRA adapters, 6 files, 75 MB) and the earlier models
  (taggers C8L, 2.06 GB, and C3, 976 MB; L12 on MuRIL-large, `part3/weights/sense_lora_large/`, 36 files, 0.45 GB; L12 on
  MuRIL-base, `part3/weights/sense_lora/`, 38 files, 1.2 GB) come from S3 with
  `python fetch_large_files.py` from the repository root; the public models (MuRIL base, IndicXlit, Gemma 4 E4B; Sarvam-M with
  `--with-baseline`) at their pinned revisions, every file's SHA-256 checked, with
  `cd part3 && .venv/bin/python -m eval.release.download_models --dest models --env-out cluster.env`;
  every model, its revision and SHA-256: `part3/eval/release/weights.md`.
- **Part 4:** `cd part4 && bash jobs/setup_envs.sh --prefetch` builds both environments (core `part4/requirements.txt`,
  pronunciation `part4/pronunciation/requirements.txt`) and downloads every pinned checkpoint (`part4/README.md`). The trained naturalness and speaker-similarity weights ship in `part4/models/`
  and `part4/speaker_similarity/models/`; the public checkpoints load at pinned revisions (download links in
  `part4/pronunciation/README.md`).

Every model, prompt, seed and setting each part uses is listed in its README and in `freeze.txt`; training batch sizes
and data order are fixed in each part's training configs and code (Part 1: `part1/freeze.txt` and
`part1/src/post_asr/byt5_training/`; Part 2: `part2/src/training/configs/` and `settings.py`; Part 3: its freeze block and
`part3/eval/release/weights.md`; Part 4: `part4/README.md`).

## Licences and attribution

Each part lists what it ships, with the licence and the notices its third-party licences require: `part1/README.md`
("Licences and attribution"), `part1/weights/README.md` and `part1/data_manifest.csv`; `part2/NOTICE` and
`part2/data_manifest.csv`; `part3/NOTICE`, `part3/eval/release/weights.md` and `part3/docs/release/data_manifest_part3.csv`;
`part4/README.md` section 6 and `part4/data_manifest.csv`. Licence texts: `part1/LICENSES/`, `part2/LICENSES/`,
`part3/LICENSES/`, `part4/LICENSES/`.

`data_manifest.csv` at the repository root combines the four parts' manifests (column `part`; every part's own columns, empty where
a part has no such column) plus the Part 4 listener-check row; it is the end-term ZIP's top-level `data_manifest.csv`.
- Built with indic-transcribe-core from Bodhan AI / AI4Bharat. Built with indic-transcribe-flex from Bodhan AI / AI4Bharat.
  The Part 1 ByT5 correctors and the Part 2 final system's OmniVoice adapter and GOP recogniser were trained on these
  models' transcriptions: they are Derivatives under the Indic Open Model License v1.0 and are made available under it.
- Built with Higgs Materials licensed from Boson AI USA, Inc., Copyright Boson AI USA, Inc., All Rights Reserved and
  Meta Llama 3 licensed under the Meta Llama 3 Community License, Copyright Meta Platforms, Inc., All Rights Reserved.
  Models trained with OmniVoice's Higgs Audio 2 tokenizer are named "Higgs Audio 2 ..." (`part2/NOTICE`,
  `part4/README.md` section 6).
- The Seed-VC checkpoints and Part 2's Seed-VC code are GPL-3.0 (`part2/NOTICE`, `part2/LICENSES/GPL-3.0.txt`); the
  OmniVoice adapters, the GOP recognisers, the optional emotion weights of
  `part2/experiments/31_emotion_lora_ea4/` and Part 4's trained weights are for non-commercial use (CC-BY-NC); the donor
  banks and the Part 1 manifests carry CC-BY-4.0 data with its attribution.

## Large files

Large binary files are not in git: files over GitHub's 100 MiB limit, and the bulky model files of Parts 2 and 3. They
are stored in the publicly readable S3 bucket `rime-weights`, each at a fixed object version with its size and SHA-256:
the `url` column of the lists below is each file's direct link,
`https://rime-weights.s3.ap-south-1.amazonaws.com/<key>?versionId=<s3_version_id>` (key and version from the `s3_uri`
and `s3_version_id` columns).
`python fetch_large_files.py` downloads the missing ones over HTTPS (no account or tool needed; the AWS CLI is the
fallback) and verifies every SHA-256 (`--check` verifies only). The root list, `large_files.tsv` (93 files), holds:
- **Part 1:**
  - the four ByT5 correctors (`part1/weights/byt5_<language>/byt5_best/model.safetensors`, 1.2 GB each; every other
    file of `part1/weights/` is in git);
  - `part1/manifests/maithili/pipeline_manifest_full.csv`, an extra-language detail manifest (the Bhojpuri manifests
    are all in git).
- **Part 3:**
  - the shipped spelling ranker's adapter (`part3/weights/spell_freq/adapter/adapter_model.safetensors`, 6.3 MB; its head and
    config are in git);
  - the shipped tagger, a LoRA adapter (`part3/weights/tagger_lora_large/tagger_lora_large.pt`, 150 MB; its meta.json,
    tokenizer files and SHA256SUMS are in git) and the weights of the shared MuRIL-large it sits on
    (`part3/weights/muril-large-cased/model.safetensors`, 1.01 GB; its config and tokenizer are in git);
  - the 6 files over 1 MB of the shipped short-form reader, two LoRA adapters on MuRIL-large (`part3/weights/sense_lora_large_2/`,
    75 MB; its other 11 files are in git);
  - the earlier models: the taggers C8L (`part3/weights/tagger_v7_C8L/tagger_v7_C8L.pt`, 2.06 GB) and C3
    (`part3/weights/tagger_v7_C3/tagger_v7_C3.pt`, 976 MB), and the files over 1 MB of L12 on MuRIL-large
    (`part3/weights/sense_lora_large/`, 36 files, 0.45 GB) and on MuRIL-base (`part3/weights/sense_lora/`, 38 files, 1.2 GB).
- **Part 2, optional research only:** the weights of the emotion mode in `part2/experiments/31_emotion_lora_ea4/weights/`
  (two LoRA deltas of 46 MB and the 2.5 GB Joint B1 export; not used by any submitted output; not fetched by
  `setup_all.sh`; `python fetch_large_files.py --only part2/experiments/31_emotion_lora_ea4/`).

Part 2 keeps its own list, `part2/large_files.tsv`: its trained weights and the two systems' donor banks (25,471 files,
9.2 GB) in `s3://rime-weights/part2/large/`, fetched with `cd part2 && python fetch_large_files.py`.
