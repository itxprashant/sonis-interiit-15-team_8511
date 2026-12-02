# GPU cluster — Inter IIT (`PROJECT`)

Account for this repo. The site's own usage manual is not kept in the repo.

> Reference for the account and the cluster. **Agents: the binding rules are in [cluster.md](cluster.md); read that first.**

| | |
|---|---|
| Host | `login.example.org` |
| User | `user` (teammate); **Member A's login is `user`** (`ssh user@login.example.org`, key auth works, no password) |
| Password / project | `.env` → `CLUSTER_PASSWORD`, `CLUSTER_PROJECT` |
| Home | `/path/to/home` (teammate) |
| Flash (same Lustre) | `/path/to/flash-home` (`~/flash`) |
| Inter IIT workdir | `/path/to/workdir` (`.env` → `CLUSTER_WORKDIR`) |
| Inter IIT project | `PROJECT` |
| Other project on this account | `OTHER` — do not bill Inter IIT jobs to it |
| GPUs | NVIDIA A100 80 GB (`gpuNNN`) |
| Help | the cluster's help desk |

Off site: connect through the site's network access first.

## 1. Login from this laptop

Creds live in repo-root `.env` (gitignored). After the one-time key install, password is unused:

```bash
ssh cluster
```

One-shot (login shell, so `jobstatus` is on PATH):

```bash
set -a && source .env && set +a
ssh -o LogLevel=ERROR "$CLUSTER_USER@$CLUSTER_HOST" 'bash -lc "hostname; jobstatus -answu \$USER"'
```

(`tools/cluster-ssh.sh` is not in the repo.)

Prompt on a login node: `[user@CLUSTER login0N ~]`. On a compute node it shows `gpuNNN`.

## 2. Limits (live 27 Oct 2026 — re-read with the check below)

Per **user**, not per project. Two projects do not double the slots.

| Queue | Max walltime |
|---|---|
| `standard` | 96 h |
| `high` | 96 h |
| `debug` | 30 min (free) |

Waiting in a queue costs nothing.

```bash
jobstatus -Qf standard | grep -E 'max_queued|max_run|queued_jobs_threshold|resources_(max|min|default)|cost_factor'
```

## 3. Submit — always `-P PROJECT`

Server default walltime is **1 minute**. Always set it. `ncpus` must be `16 × ngpus`.

```bash
# smoke test (free)
submit -I -q debug -P PROJECT -l select=1:ncpus=16:ngpus=1 -l walltime=00:30:00

# paid interactive
submit -I -q standard -N shell -P PROJECT -l select=1:ncpus=16:ngpus=1 -l walltime=00:30:00
```

| GPUs | `select=` |
|---|---|
| 1 | `1:ncpus=16:ngpus=1` |
| 2 | `1:ncpus=32:ngpus=2` |
| 4 | `1:ncpus=64:ngpus=4` |
| 8 | `1:ncpus=128:ngpus=8` |

Batch script: `# scheduler directive` lines first, **absolute** `-o`/`-e` paths, `python -u`, no `# scheduler directive -V`. Size walltime from a debug run, then ×1.25. You cannot extend a running job (`jobalter` is refused).

```bash
# scheduler directive -S /bin/bash
# scheduler directive -N rime
# scheduler directive -P PROJECT
# scheduler directive -q standard
# scheduler directive -l select=1:ncpus=16:ngpus=1
# scheduler directive -l walltime=05:00:00
# scheduler directive -o /path/to/workdir/logs/rime.out
# scheduler directive -e /path/to/workdir/logs/rime.err
cd /path/to/workdir
```

## 4. Status

```bash
jobstatus -answu $USER
jobstatus -T -u $USER
jobstatus -xf <id>.cluster | grep -E 'Job_Name|project|job_state|resources_used.walltime|Resource_List.walltime|Exit_status|comment'
jobcancel <id>.cluster
```

States: `Q` queued, `R` running, `H` held, `E` exiting, `F` finished (`jobstatus -x`). Running job shows the node, e.g. `gpuNNN/0*64`. Hop on with `ssh gpuNNN` only while that job is yours.

`H` + `Hold_Types = u` + the accounting hook = budget cannot cover the **requested** walltime. Waiting is free; delete held jobs you do not want.

## 5. Rules that bite

- **No compute on login nodes.** Repeated warnings can disable the account. `jobstatus` / `submit` / `<accounting CLI>` / `tail` / `scp` are fine. `import torch`, training, big `find`/`du` are not.
- **No internet** on login or compute. `pip` / `conda` / `git clone` / HF downloads fail. Stage wheels, models, and data here, then `rsync`. In jobs: `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`.
- Do not use `/scratch` (local disk of that node only). Inter IIT code, data, models, and job logs go in `/path/to/workdir`. This account can read and write it. Personal scratch stays in `~` / `~/flash`.
- Billing: reserved at start for **requested** walltime. Unused time is not always refunded immediately. Debug was 0.00 in every recorded job.
- Home is mode 755 and new files 644. Do not put tokens in plain files. `.env` stays on the laptop.

```bash
<accounting CLI> login
<accounting CLI> checkbalance project -n PROJECT
<accounting CLI> report project -n PROJECT -l
```

`<accounting CLI>` is `<accounting CLI path>` if PATH is empty. Do not run `acquire` / `deposit` / `refund` / `withdraw`.

## 6. Copy

```bash
set -a && source .env && set +a
rsync -avP --partial ./data/ "$CLUSTER_USER@$CLUSTER_HOST:$CLUSTER_WORKDIR/data/"
```

If uploads hang after a few KB over VPN, lower the local interface MTU (1200 worked on WSL).

## 7. Software

```bash
module avail 2>&1 | grep -iE 'cuda|conda|nccl|python|apptainer'
```

System `python3` on the login node is not a training env. Build a venv or conda-pack on a machine with internet, copy it in, test inside a debug job. Do not `import torch` on the login nodes.

## 8. What is where on the cluster (shared models, data, envs)

What was there on 2026-11-02 (`R=/path/to/workdir`):

| Need | Where |
|---|---|
| Models | `R/models/` (omnivoice, whisper-large-v3, indic-transcribe-core/flex, sarvam-m, qwen3-4b-instruct-2507, gemma-4-e4b-it, indic-conformer, mms, ...) |
| MuRIL base (tagger encoder), sha-checked | `R/tagger_heads_a100/muril-base-cased/` |
| Datasets | `R/data/` (aksharantar `hin.zip` `tam.zip` + others, dakshina, indicvoices, kathbath, mucs2021, svarah, vaani, ...) |
| Python: torch + rapidfuzz + numpy + transformers | conda env `/path/to/anaconda3/envs/main` (Python 3.13); other envs in `anaconda3/envs/` |
| transformers 4.57.6 (the heads code needs `<5`) | venv layered on top: `R/tagger_heads_a100/.venv` (activate after conda) |
| Previous A100 run of the 6-variant heads ablation (V1..V6, checkpoints, `SUMMARY.md`) | `R/tagger_heads_a100/out_heads/` |
| Mid-term tagging data: Gemma-tagged `gemma_v1` (411,498 rows, 14 types + lang; `stats.md` beside it). The final tagger's data and runs are in the sandbox: `W/final_v7/data/train_v7.jsonl`, `W/final_v7/runs/B_s4/ckpt_30000.pt` (B_s4; the shipped tagger C3's checkpoint `W/final_v7/runs/C3/ckpt_8000.pt`, whose weights-only export `weights/tagger_v7_C3/` is the jobs' default) | `R/member_b/rime-train/out/train/gemma_v1.jsonl.gz` |
| Its inputs: cleaned rows, raw Gemma shards, extra inputs (PHINC, Hinglish-TOP, CMU-DoG, Sangraha-ta, `claude_synth.jsonl`, 425 gold texts) | `R/member_b/rime-train/out/{clean,clean_extra,tag}/`, `R/member_b/inputs/`, green sources `R/datasets_green/` |
| Tagging prompt v3e (copy of `member_b/tagger-train`) and job scripts | `R/member_b/rime-train/tag/prompt.py`, `R/member_b/rime-train/jobs/` |
| MuRIL tagger trained on `gemma_v1` (V1, V2 = picked) + preds, `SUMMARY.md` | `R/member_b/rime-train/out/models/v1/` |
| Gemma 4 31B weights (served with vLLM for tagging) | `R/gemma31/` *(not inspected; check `R/member_b/rime-train/jobs/tag.sh` for the exact snapshot)* |
| Reference job script | `R/tagger_heads_a100/job_tagger_heads.sh` |
