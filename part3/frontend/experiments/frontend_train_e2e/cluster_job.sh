#!/bin/bash
# resources: 16 CPUs, 1 GPU
# time limit: 01:30:00
#
# Train MuRIL tagger (V1 one-head, V3 two-head) + transliteration model, then evaluate the composed frontend.
# Smoke (free):  submit -q debug -l walltime=00:30:00 -v SMOKE=1 -N rime_e2e_smoke -o <W>/logs/rime_e2e_smoke.log cluster_job.sh
# Full:          submit cluster_job.sh          (after frontend/experiments/frontend_train_e2e/cluster_sync.sh)
# Read docs/cluster/cluster.md before editing.
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
set -uo pipefail
R=/path/to/workdir
W=$R/member_a
RUN=$W/rime
cd "$RUN"
if ! command -v module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi
module load cuda/13.0 2>/dev/null || echo "WARN: cuda module not loaded"
set +u
source /path/to/anaconda3/etc/profile.d/conda.sh
conda activate /path/to/anaconda3/envs/main
source $R/tagger_heads_a100/.venv/bin/activate          # transformers 4.57.6 (<5) layered on top
set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export PYTHONPATH=$RUN
export ENCODER=$W/models/muril-base-cased
export AKSHARANTAR_DIR=$R/data/aksharantar

if [ "${SMOKE:-0}" = 1 ]; then
  export N_TRAIN=1600 N_DEV=200 N_TEST=300 EPOCHS=1 XLIT_MINUTES=3 AKS_MAX=40000 XLIT_N_CASES=1000 EVAL_N=100
else
  export N_TRAIN=30000 N_DEV=1500 N_TEST=3000 EPOCHS=3 XLIT_MINUTES=20 AKS_MAX=300000 XLIT_N_CASES=6000
fi
python - <<'PY' || { echo "FAIL: env check"; exit 1; }
import torch, transformers, rapidfuzz, numpy
assert torch.cuda.is_available(), "no GPU"
print("torch", torch.__version__, "| transformers", transformers.__version__, "|", torch.cuda.get_device_name(0))
PY
[ -s "$ENCODER/pytorch_model.bin" ] || { echo "FAIL: missing $ENCODER"; exit 1; }
[ -s "$AKSHARANTAR_DIR/hin.zip" ] || { echo "FAIL: missing aksharantar"; exit 1; }
echo "git: $(cat $RUN/.synced_sha 2>/dev/null)  smoke=${SMOKE:-0}  $(date)"

E="python -m frontend.experiments.frontend_train_e2e.run"
for V in V1 V3; do echo "==== tagger $V $(date +%T)"; TAGGER_VARIANT=$V $E tagger || exit 1; done
echo "==== xlit $(date +%T)"; $E xlit || exit 1
for V in V1 V3; do echo "==== eval $V $(date +%T)"; TAGGER_VARIANT=$V $E eval || exit 1; done
echo "==== done $(date +%T)"
