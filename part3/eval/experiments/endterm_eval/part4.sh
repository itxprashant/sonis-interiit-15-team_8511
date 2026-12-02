#!/bin/bash
# resources: 8 CPUs, 1 GPU, 64G RAM
# time limit: 01:30:00
# Part 4's evaluator on a finished bench run (README): the manifest (bench env), judge.py (its conda env, one GPU), the report.
#   RUN       the run folder: a name under $W/holy_out, or an absolute path; '+'-joined: several runs, one after another
#   SYSTEMS   '+'-joined systems spoken in each run (default spans@e2e+rules@e2e+baseline@e2e+oracle); `traced` = the systems
#             traced in each folder (ablation arms of ablate.sh SPEAK=1, which trace only what they speak)
#   HEAD      a scored run (name or path): each run's REPORT.md also compares it with HEAD, per system, paired by reply; HEAD
#             may be the first run of RUN (scored first, reported alone)
#   TEXT      spoken (default: each clip against the text its voice was given, in <run>/part4/) or gold (against the reply's
#             gold spoken text, the same for every system, in <run>/part4_gold/; HEAD must be scored with TEXT=gold too)
#   JUDGE_PY  the evaluator (default $R/member_d/judge/judge.py)
# A run whose part4/scores.csv (part4_gold/ with TEXT=gold) exists is not rescored (delete it and part4/work to rescore). submit from the repo root.
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
set -eo pipefail
CLUSTER_ROOT=${JOB_WORKDIR:?submit from the repo root}
source "$CLUSTER_ROOT/cluster.env" && source "$CLUSTER_ROOT/shared/jobs/common.sh" || { echo "!!!! cluster.env or common.sh missing in $CLUSTER_ROOT"; exit 1; }
cd "$CLUSTER_ROOT"
: "${RUN:?RUN=<run folder>}"; dir_of() { case $1 in /*) echo "$1" ;; *) echo "$W/holy_out/$1" ;; esac; }
JUDGE_PY=${JUDGE_PY:-$R/member_d/judge/judge.py}
H=${HEAD:+$(dir_of "$HEAD")}
TEXT=${TEXT:-spoken}; case $TEXT in spoken) P=part4 ;; gold) P=part4_gold ;; *) echo "!!!! TEXT=$TEXT: spoken or gold"; exit 1 ;; esac
cache_env tmp mpl                                                              # judge.py finds Whisper in the default HF cache: no HF_HOME / XDG
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONPATH=$PWD OMP_NUM_THREADS=4
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
date; hostname; nvidia-smi --query-gpu=name --format=csv,noheader; echo "sha $(cat .synced_sha 2>/dev/null) RUN=$RUN HEAD=${H:-none} TEXT=$TEXT"
IFS=+ read -ra RUNS <<< "$RUN"; FAILED=()                                     # one run failing does not stop the others
for r in "${RUNS[@]}"; do
  D=$(dir_of "$r"); echo "==== $D $(date +%T)"
  "$TORCH_PY" -m eval.experiments.endterm_eval.part4 manifest "$D" ${SYSTEMS:+--systems "$SYSTEMS"} --text "$TEXT" || { FAILED+=("$r"); continue; }
  if [ ! -s "$D/$P/scores.csv" ]; then
    rm -rf "$D/$P/work"                                                        # features of another manifest would not line up
    (
      source /etc/profile.d/modules.sh 2>/dev/null || true; module load cuda/13.0 2>/dev/null || true
      set +u; source "$CONDA_SH"; conda activate "$CONDA_MAIN_ENV"; set -u
      python "$JUDGE_PY" --manifest "$D/$P/manifest.csv" --out "$D/$P/scores.csv" --work "$D/$P/work"
    ) || { FAILED+=("$r"); continue; }
  fi
  HH=$H; [ "$H" = "$D" ] && HH=                                                 # the headline itself, in the same job: no self-comparison
  "$TORCH_PY" -m eval.experiments.endterm_eval.part4 report $HH "$D" --text "$TEXT" | tee "$D/$P/REPORT.md" || FAILED+=("$r")
done
echo "failed runs: ${FAILED[*]:-none}"; date
[ ${#FAILED[@]} -eq 0 ]
