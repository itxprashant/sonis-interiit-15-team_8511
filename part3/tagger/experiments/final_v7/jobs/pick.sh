#!/bin/bash
# resources: 16 CPUs, 1 GPU, 96G RAM
# time limit: 02:00:00
# The A-vs-B pick (plan §7): per run, the checkpoint with the best v5dev macro-F1 (train_log "dev step"), decoded on dev-R tune and
# hold, then the bench's xlit e2e + spans@e2e + score. Validation and test are NOT run here (test is read once, later).
#   smoke:  submit -q debug -l walltime=00:30:00 -v RUNS=A_s4,N_ITEMS=2 tagger/experiments/final_v7/jobs/pick.sh
#   full:   submit tagger/experiments/final_v7/jobs/pick.sh
# Variables: RUNS (+ list (submit -v splits on commas) of run names under $W/final_v7/runs, default the six), SPLITS (tune,hold), OUT ($W/final_v7/pick),
# SET (devr; clean with SPLITS=validation for the report-only run), N_ITEMS (per pair x slice, smoke only), RIME (code dir, default $W/rime_v5r).
# Site values (W, TORCH_PY, MURIL_DIR, XLIT_MODEL_DIR, CONDA_SH, CONDA_MAIN_ENV, TRAINER_VENV) come from cluster.env; submit from the repo root (docs/cluster/cluster.md).
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
set -o pipefail
CLUSTER_ROOT=${JOB_WORKDIR:?submit from the repo root}                            # cluster.env and shared/jobs/common.sh live there
source "$CLUSTER_ROOT/cluster.env" && source "$CLUSTER_ROOT/shared/jobs/common.sh" || { echo "!!!! cluster.env or common.sh missing in $CLUSTER_ROOT"; exit 1; }
RUNS=${RUNS:-A_s4+A_s5+A_s6+B_s4+B_s5+B_s6}; SPLITS=${SPLITS:-tune+hold}
OUT=${OUT:-$W/final_v7/pick${N_ITEMS:+_smoke}}
RIME=${RIME:-$W/rime_v5r}; cd "$RIME" || exit 1
cache_env inductor triton xdg tmp hf mpl; mkdir -p "$OUT"                          # TORCH_PY: the bench env (holy.sh)
export ENCODER=${ENCODER:-$MURIL_DIR} MLM=${MLM:-$MURIL_DIR} XLIT_DIR=${XLIT_DIR:-$XLIT_MODEL_DIR}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 PYTHONPATH=$RIME SET=${SET:-devr}
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
source /etc/profile.d/modules.sh 2>/dev/null || true
module load cuda/13.0 2>/dev/null || true
source $CONDA_SH
conda activate $CONDA_MAIN_ENV
source $TRAINER_VENV/bin/activate          # the trainer's env (decode)
date; hostname; nvidia-smi --query-gpu=name --format=csv,noheader; echo "sha $(cat .synced_sha 2>/dev/null) runs=$RUNS splits=$SPLITS out=$OUT"
FAILED=()
bench() {  # dir stage args...
  local d=$1; shift
  OUT_DIR=$d $TORCH_PY -u -m eval.runner.bench "$@" >> "$d/log_bench.txt" 2>&1 || { echo "!!!! $d: bench $* FAILED"; tail -15 "$d/log_bench.txt"; FAILED+=("$d $*"); return 1; }
}
IFS="+," read -ra RL <<< "$RUNS"; IFS="+," read -ra SL <<< "$SPLITS"
for s in "${SL[@]}"; do
  mkdir -p $OUT/items_$s; SPLIT=$s bench $OUT/items_$s items || exit 1
  echo "items $s: $(python -c "import json,sys; print(json.load(open(sys.argv[1]))['n'])" $OUT/items_$s/items.json)"
done
for r in "${RL[@]}"; do
  RD=$W/final_v7/runs/$r
  best=$(python - "$RD/train_log.txt" <<'EOF'
import re, sys
b = None
for l in open(sys.argv[1]):
    m = re.match(r"dev step (\d+) macro_f1 ([\d.]+)", l)
    if m and (b is None or float(m.group(2)) > b[1]): b = (int(m.group(1)), float(m.group(2)))
print(f"{b[0]} {b[1]}")
EOF
)
  step=${best% *}; echo "==== $r: best v5dev macro-F1 ${best#* } at step $step $(date +%T)"
  test -f $RD/ckpt_$step.pt || { echo "!!!! $r: no ckpt_$step.pt"; FAILED+=("$r ckpt"); continue; }
  for s in "${SL[@]}"; do
    D=$OUT/${r}_$s; mkdir -p $D; cp $OUT/items_$s/items.json $D/
    echo "$r step $step macro_f1 ${best#* }" > $D/ckpt.txt
    python -u -m tagger.experiments.final_v7.train --load $RD/ckpt_$step.pt --items $D/items.json --out $D 2>&1 | grep -v Warning | tail -2
    test -f $D/labels_tagger.json || { echo "!!!! $r $s: decode FAILED"; FAILED+=("$r $s decode"); continue; }
    SPLIT=$s bench $D xlit e2e && SPLIT=$s bench $D run spans e2e && SPLIT=$s bench $D score
    grep -E "^\| (tagger|spans@e2e) " $D/REPORT.md
  done
done
echo "failed: ${#FAILED[@]} ${FAILED[*]}"; date
[ ${#FAILED[@]} -eq 0 ]
