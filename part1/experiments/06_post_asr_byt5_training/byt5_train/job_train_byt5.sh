#!/usr/bin/env bash
# ByT5-small post-ASR correction using the defaults in train_byt5.py.
# Run (one A100):
#   mkdir -p logs/byt5_train
#   bash job_train_byt5.sh > logs/byt5_train/train.log 2>&1
# Prerequisites: the pinned checkpoint is downloaded to <project_root>/models/byt5-small;
# byt5_pairs.csv and lb_clips.csv are present beside this script.
# Training writes byt5_best/ and byt5_pred.csv in this project.
# GPU estimate: one A100, approximately 0.5-2 GPU-hours; 4-hour walltime reservation.
# The estimate is unmeasured. This is a single-GPU full run, not a pilot.

set -uo pipefail
HERE=<project_root>/a team member/byt5_train
ROOT=<project_root>
MODEL_DIR=$ROOT/models/byt5-small
MODEL_REV=68377bdc18a2ffec8a0533fef03b1c513a4dd49d
cd "$HERE" || { echo "FAIL: project directory not found: $HERE"; exit 1; }
echo "Checkpoint: google/byt5-small@$MODEL_REV ($MODEL_DIR)"

if ! command -v module >/dev/null 2>&1; then
  if [ ! -f /etc/profile.d/modules.sh ]; then
    echo "FAIL: modules initialization file not found"
    exit 1
  fi
  source /etc/profile.d/modules.sh
fi
if ! module load cuda/13.0; then
  echo "FAIL: unable to load cuda/13.0"
  exit 1
fi

CONDA_SH="<python_env>"
if [ -f "$CONDA_SH" ]; then
  set +u
  source "$CONDA_SH"
  if ! conda activate main; then
    echo "FAIL: unable to activate conda environment main"
    exit 1
  fi
  set -u
else
  echo "FAIL: conda.sh not found at ${CONDA_SH}"
  exit 1
fi

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export OMP_NUM_THREADS=3
export MKL_NUM_THREADS=3
export TOKENIZERS_PARALLELISM=false
# train_byt5.py batches tensors directly and does not create DataLoader workers.

if [ ! -f "$MODEL_DIR/config.json" ] || [ ! -f "$MODEL_DIR/pytorch_model.bin" ]; then
  echo "FAIL: pinned ByT5 checkpoint missing or incomplete at $MODEL_DIR"
  exit 1
fi
for input in byt5_pairs.csv lb_clips.csv; do
  if [ ! -f "$HERE/$input" ]; then
    echo "FAIL: required input missing: $HERE/$input"
    exit 1
  fi
done
if [ -e "$HERE/byt5_pred.csv" ]; then
  echo "FAIL: refusing to overwrite existing $HERE/byt5_pred.csv"
  exit 1
fi

python - <<'PY'
import pandas as pd
import torch
import transformers
from transformers import ByT5Tokenizer, T5ForConditionalGeneration

if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
    raise SystemExit("FAIL: no CUDA GPU is visible")
if ByT5Tokenizer().pad_token_id is None:
    raise SystemExit("FAIL: ByT5 tokenizer preflight failed")
pairs = pd.read_csv("byt5_pairs.csv", keep_default_na=False)
clips = pd.read_csv("lb_clips.csv", keep_default_na=False)
if not {"key", "split", "source", "target"}.issubset(pairs.columns):
    raise SystemExit("FAIL: byt5_pairs.csv is missing required columns")
if not {"key", "split", "src3a"}.issubset(clips.columns):
    raise SystemExit("FAIL: lb_clips.csv is missing required columns")
if len(pairs) != 9637 or pairs["split"].value_counts().to_dict() != {"train": 9037, "dev": 600}:
    raise SystemExit("FAIL: byt5_pairs.csv row count or split sizes differ from the verified inputs")
if len(clips) != 5149 or clips["split"].value_counts().to_dict() != {"dev": 2744, "test": 2405}:
    raise SystemExit("FAIL: lb_clips.csv row count or split sizes differ from the verified inputs")
print(
    f"preflight OK: torch={torch.__version__}, transformers={transformers.__version__}, "
    f"GPU={torch.cuda.get_device_name(0)}"
)
PY
if [ $? -ne 0 ]; then
  echo "FAIL: Python/GPU/data preflight failed"
  exit 1
fi

if ! python train_byt5.py --init "$MODEL_DIR"; then
  echo "FAIL: train_byt5.py exited unsuccessfully"
  exit 1
fi

python - <<'PY'
from pathlib import Path
import pandas as pd

done = Path("byt5_best/DONE")
pred_path = Path("byt5_pred.csv")
if not done.is_file() or not pred_path.is_file():
    raise SystemExit("FAIL: training did not produce byt5_best/DONE and byt5_pred.csv")
expected = pd.read_csv("lb_clips.csv", usecols=["key", "split"], keep_default_na=False)
pred = pd.read_csv(pred_path, keep_default_na=False)
if list(pred.columns) != ["key", "split", "byt5"] or len(pred) != 5149:
    raise SystemExit("FAIL: byt5_pred.csv has the wrong schema or row count")
if not pred[["key", "split"]].equals(expected) or (pred["byt5"] == "").any():
    raise SystemExit("FAIL: prediction keys/splits differ from inputs or a prediction is empty")
print(f"output validation OK: {len(pred)} predictions; {done.read_text().strip()}")
PY
