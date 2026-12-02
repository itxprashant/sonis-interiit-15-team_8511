# Compute ledger

**Question.** How many GPU-hours did the Part 3 work use, by phase? The end-term report must state the GPU type and the total
(`docs/reference/Evaluation.md`, "Compute and data").

**Inputs.**
- `job_ids.txt`: the batch job ids we submitted (one per line, `#` comments). Only ids we submitted.
- `jobs.csv`: written by `collect.sh` from `jobstatus -x -f`: job id, name, queue, ngpus, walltime used, GPU-hours, state.
  GPU-hours = ngpus x walltime used (the account is billed for the reserved walltime, which is more; the report states used time).
- `phases.csv`, kept by hand: `job_id,phase,note,estimate[,gpu_hours]`. `estimate` is 1 when the hours are a guess. `gpu_hours` is
  read only for a job that `jobs.csv` does not have (batch forgets old jobs; take the hours from `docs/LOGBOOK.md`).

**Update.**
```bash
# on the login node, from the repo root (read only: jobstatus, no compute)
eval/experiments/compute_ledger/collect.sh            # ids from job_ids.txt; or pass ids
python3 eval/experiments/compute_ledger/ledger.py sum # the table: jobs, GPU-h, of which estimated, of which debug queue, per phase
```
`collect.sh` keeps the old `jobs.csv` row of a job batch no longer lists. A job in `jobs.csv` with no phase shows as `(unassigned)`.
`raw/` (the jobstatus dumps) is not committed.

**Check.** `pytest eval/experiments/compute_ledger` runs the parser and the sums on a fake `jobstatus -x -f` output.

**Criterion.** The total in the report equals the sum of this table; each estimated row is marked as an estimate.
