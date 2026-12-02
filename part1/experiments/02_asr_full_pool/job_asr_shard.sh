#!/bin/bash
#
# indic-transcribe-core ASR (bho, 10 beams) on shard K of N of MANIFEST, with the pipeline's own run_asr code
# (asr_shard.py). 8 worker processes x 2 threads on one A100 = the calibrated setting of the 490 h run
# (vaani_490h/calibration: 8 workers ~2.6 clips/s on the stress sample; ~4 clips/s per GPU over the full run), hence
# ncpus=16 for 1 GPU rather than the usual 4 -- measured, see README.
# Run:     smoke: SET=smoke K=0 N=1 bash job_asr_shard.sh > logs/asr_smoke.log 2>&1
#          full:  for k in $(seq 0 19); do SET=todo K=$k N=20 bash job_asr_shard.sh > logs/todo_$k.log 2>&1; done   (one GPU per shard)
# Needs: manifests/{smoke,todo}.csv (build_manifest.py), models/indic-transcribe-core.
set -uo pipefail
cd <work>/asr_all
if ! command -v module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi
module load cuda/13.0
CONDA_SH="<python_env>"
set +u; source "$CONDA_SH"; conda activate <python_env>; set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export PYTHONPATH=<earlier_run>/vaani_490h${PYTHONPATH:+:$PYTHONPATH}
SET=${SET:?}; K=${K:?}; N=${N:?}
echo "host $(hostname) set $SET shard $K/$N $(date)"
[ -r manifests/$SET.csv ] || { echo "PREFLIGHT FAIL: manifests/$SET.csv"; exit 1; }
[ -r <models>/indic-transcribe-core/model.safetensors ] || { echo "PREFLIGHT FAIL: model"; exit 1; }
python -c "import torch, soundfile; from src_pipeline_final import run_asr; assert torch.cuda.is_available(); print('GPU', torch.cuda.get_device_name(0))" \
  || { echo "PREFLIGHT FAIL: imports/GPU"; exit 1; }
python -u asr_shard.py --manifest manifests/$SET.csv --out runs/$SET/shard_$(printf %02d $K)of$N --k "$K" --n "$N"
echo "exit $? $(date)"
