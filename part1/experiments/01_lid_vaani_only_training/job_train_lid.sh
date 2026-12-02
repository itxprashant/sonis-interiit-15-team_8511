#!/bin/bash
#
# What: Hindi-vs-Bhojpuri audio LID trained ONLY on Vaani audio (PS-compliant):
#   1 build_splits.py  speaker-disjoint 70/15/15, 5,000 clips/class (Hindi = Vaani Hindi Jharkhand; Bhojpuri = Vaani
#                      Bhojpuri, all districts, minus transcribed clips and the 500 comparison clips)
#   2 extract.py       frozen CLSRIL-23 pooled features (same recipe as the old filter) from the parquet audio
#   3 train.py         linear head, AdamW, best validation accuracy -> best.pt, curves, classifier.joblib
#   4 evaluate.py      new filter on the 500 comparison clips + ASR CER of kept/dropped on the transcribed set
# Encoder is frozen: only a 1536->2 linear classifier is trained.
# Run:    cd <lid_study>/lid_vaani && bash job_train_lid.sh > logs/vaani_jh_v1/job.log 2>&1
# Watch:  tail -f logs/vaani_jh_v1/job.log
# Resumable: finished steps (splits, per-split features) are skipped on a re-run.
set -uo pipefail
cd <lid_study>/lid_vaani
if ! command -v module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi
module load cuda/13.0
CONDA_SH="<python_env>"
set +u; source "$CONDA_SH"; conda activate <python_env>; set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
TAG=vaani_jh_v1
ENC=<earlier_run>/vaani_490h/model_final/lid/clsril23-hf
echo "host: $(hostname)  $(date)"

# ---- preflight
for f in "$ENC/config.json" "$ENC/pytorch_model.bin" \
         <lid_study>/lid_eval/results/preasr_lid_v1/details/asr_with_lid.csv \
         <earlier_run>/captioner_lid_500/data/manifest.csv; do
  [ -r "$f" ] || { echo "PREFLIGHT FAIL: $f"; exit 1; }; done
python -c "import torch, soundfile, scipy, sklearn, joblib, matplotlib, pyarrow; from transformers import Wav2Vec2Model; assert torch.cuda.is_available(); print('GPU', torch.cuda.get_device_name(0))" \
  || { echo "PREFLIGHT FAIL: imports/GPU"; exit 1; }

[ -d splits/$TAG ] || python -u build_splits.py --per-class 5000 --max-per-speaker 20 --seed 42 --out splits/$TAG || exit 1
python -u extract.py --splits splits/$TAG --out features/$TAG || exit 1
python -u train.py --features features/$TAG --encoder "$ENC" --out results/$TAG/train || exit 1
python -u evaluate.py --classifier results/$TAG/train/classifier.joblib --out results/$TAG/eval || exit 1
echo "DONE $(date)"
