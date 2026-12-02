# The cluster: rules for agents

> **Read this before running anything on the GPU cluster. These rules are binding.** Account, login, limits, queues and the shared
> inventory are reference: [cluster_reference.md](cluster_reference.md).

## Working rules (Member A's account `user`, set 2026-11-02)

**Sandbox.** Write only inside `/path/to/workdir/member_a/` (also reachable as
`/path/to/workdir/member_a/`; `W=` below). Everything else under `/path/to/project-home/` belongs to other
people: read it (models, datasets, envs), never write, move, delete or `chmod` it. The parent `/path/to/project-home/`
itself is not listable; use the full path to `flash/workdir/...`.

**Explore before you fetch.** the cluster has no internet and downloads are very slow, but cluster-to-cluster copy is fast. Look
in the shared tree first, copy what you need into `member_a/` (or read it in place), and only then consider uploading from the laptop.
The inventory of shared models and data is in [cluster_reference.md](cluster_reference.md) §8; it changes, so re-check with `ls W/../models W/../data`, `W/../data/INVENTORY.md`.

**Site values: `cluster.env`.** Job scripts hold no machine paths. `cp cluster.env.example cluster.env` (repo root, gitignored, never commit it) and fill in
`CLUSTER_REMOTE` (login), `W`, `R`, `M`, `TORCH_PY`, `VLLM_ENV`, `CONDA_SH`, `CONDA_MAIN_ENV`, `TRAINER_VENV`, `MURIL_DIR`, `XLIT_MODEL_DIR`, `GEMMA_SNAP`, `QWEN`,
`TRAIN_OUT`; each keeps an env override (`submit -v GEMMA_SNAP=...`). Keep one file, on the laptop: `shared/jobs/sync.sh` copies it with the code, and a job
reads it from `$JOB_WORKDIR`, so `submit` from the synced repo root (`eval/jobs/run.sh` and `tagger/experiments/depth_arms/submit.sh` already `cd` there). `run.sh`, `sync.sh` and
`submit.sh` stop with an error when `CLUSTER_REMOTE` or `cluster.env` is missing. The jobs of `eval/jobs/`, the final_v7 data and training jobs and the
other current jobs start with `source "$CLUSTER_ROOT/cluster.env" && source "$CLUSTER_ROOT/shared/jobs/common.sh"` (`CLUSTER_ROOT=$JOB_WORKDIR`). Older experiment
jobs (`tagger/experiments/{two_level,attr_v6}`, `spelling_ranker/jobs`, `eval/experiments/{fallback_speed,final_vs_midterm,bhojpuri}`, `dataset_generation/data/gemma_labels/jobs`)
still set their own paths; move one onto `cluster.env` before you rerun it. `shared/jobs/common.sh` holds the blocks the jobs used to copy:
`cuda_uuid_to_index` (batch gives GPU UUIDs, vLLM wants indices), `cache_env [vllm inductor triton xdg tmp hf mpl]` (cache dirs under `$W/cache`; no argument = the first five),
`vllm_wait PORT TRIES [PID]` (poll `/v1/models` every 10 s; with a PID stop early when the server process is gone). Not read from `cluster.env`: `# scheduler directive -P` / `-o` / `-e`
header lines (batch does not expand variables there; they are placeholders). `run.sh` and `sync.sh` pass `-P "$JOB_PROJECT"`, `-o` and `-e` (under `$W/logs`)
on their `submit` line; any other `submit` needs `-P <project> -o <log> -e <log>` by hand.

**Env recipe for jobs** (offline, no `pip`; the live job scripts take these paths from `cluster.env`):
```bash
source /etc/profile.d/modules.sh; module load cuda/13.0
source /path/to/anaconda3/etc/profile.d/conda.sh
conda activate /path/to/anaconda3/envs/main
source /path/to/workdir/tagger_heads_a100/.venv/bin/activate     # transformers 4.57.6 first on the path
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$W/rime            # the repo is rsynced code only, no pip install
```

**Sending code.** Rsync only the repo (code + small frozen data), never `outputs/`, `models/`, `docs/`, `.git`, venvs, `.env*` or the 9 GB
tagging pool (the exclude list is in `shared/jobs/sync.sh`):
```bash
shared/jobs/sync.sh                      # rsync -> W/rime (CLUSTER_RIME= another folder; exclude list inside); then submit the job script
eval/jobs/run.sh smoke|full              # sync + submit the benchmark (debug / standard); judge-smoke|judge for the LLM judge
```
`sync.sh` first builds the rule-book caches locally (`outputs/{rulebook,renderer_book}`, needs `starlark-pyo3`; `PYTHON=` picks the interpreter) because the cluster envs
have no starlark package, and ships them with the code. Its own modes (`sync.sh smoke|full|balance-smoke|balance-full`) submit `eval/jobs/build.sh`, the eval-set build, not the benchmark.
Large inputs that already live on the cluster are referenced or copied cluster-side, not uploaded.

**Running.**
1. Smoke first in the free `debug` queue (30 min max, charged 0.00): `submit -q debug ...`. Never chain debug jobs to do real work.
2. Then the real run on `standard` (`-P PROJECT`, `ncpus = 16 x ngpus`, explicit `walltime` = smoke time x 1.25).
   Logs go to `W/logs/` with absolute `-o`/`-e`. Never compute on login nodes (no `import torch`, no training, no big `find`/`du`).
3. Billing is reserved for the requested walltime: request what you need, 1 GPU unless the job scales.
4. batch stores a copy of the job script when you `submit`. A job already queued keeps running the old script after you sync a
   fix (the Python it calls is read at run time, the `.batch` is not), so `jobcancel` and resubmit queued jobs whose script changed.
5. Do not touch other people's jobs (the account may show jobs that are not yours; `jobcancel` only ids you submitted).
6. Pull results back with `rsync` from `W/...` into `outputs/<experiment>/`, then write the `docs/LOGBOOK.md` entry
   (job id, queue, walltime used, git sha rsynced).

Experiment jobs live with their experiment (e.g. `frontend/experiments/*/cluster_job.sh`, `eval/experiments/*/job.sh`, `tagger/experiments/two_level/jobs/`); the eval jobs are `eval/jobs/` (`eval/RUNBOOK.md`). Each job script sets its own env (e.g. `eval/jobs/holy.sh`: `RIME`, `TAGGER_DIR`, `FB_LLM`, `OUT_DIR`, `PYTHONPATH`), so the recipe above is the generic case.

## Part 2's code (read only)

Part 2's voice system (final system, long-text path, speaker bank, eval jobs) is at
`/path/to/part2_codebook_train` (its `README.md` and `PROGRESS.md`, newest first); it is not part of the submission. The bench's
default voice is Part 2's submitted inference (`TTS_VOICE=part2_frozen`, `P2_REPO`); this folder gives its speakers (Part 2's dev
enrollees, as the reported heard numbers; unset: the shipped reference voices) and the `TTS_VOICE=part2` voice. Never write there; what its final system does and how it relates to the bridge: `frontend/bridge/README.md`
"How Part 2 merges it".

`cluster.env` points the bench at it (optional): `P2C` (that folder), `P2_PY` (their python, `$R/t1_omnivoice_lora/.venv-omni/bin/python`, a venv over
their conda env) and `P2_W` (`$R`: their `common.py` finds `models/omnivoice` under it). `eval/jobs/part2_voice.sh` sets up their env
without sourcing their `jobs/env.sh` (that one cd's into their folder and writes temp files there) and runs python with `-B` (no
bytecode written into their folder).
