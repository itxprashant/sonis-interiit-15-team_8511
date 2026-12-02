#!/bin/bash
# Runs the whole pipeline for one language on one machine, stage after stage, using every visible GPU
# (CUDA_VISIBLE_DEVICES; unset = every GPU that nvidia-smi lists; numbers here come from A100-80GB). From the
# repository root:
#   bash src/run_language.sh Maithili
# Order: audio -> ASR and language ID -> draw -> (corrector training if weights/byt5_<language>/ is missing) -> ByT5
# -> report -> manifest -> romanization + packaging (scripts/run_romanize.sh). The manifest is built at the confidence
# threshold stored in include/config.py (LANGUAGES[<language>]['conf']); there is no threshold argument. Only when that
# value is None does the run stop after the report so its confidence plot (confidence_by_quantile.png) can be read.
# The audio stage is skipped when <P1_WORK_DIR>/<language>/audio.csv exists. Every stage resumes if rerun.
#
# To spread a stage over several machines instead, run its script once per slice with J=0..NJ-1 (each script's
# header gives the resources of one slice), then the stage's merge (scripts/merge.sh STAGE=...), in the order above.
set -euo pipefail
[ $# -eq 1 ] || { echo "usage: bash src/run_language.sh <Language>   (the confidence threshold comes from include/config.py)"; exit 2; }
cd "$(dirname "$0")/.."
source scripts/env.sh
known_language "$1"
L=$1; l=${L,,}; LOG=$P1_LOG_DIR/$l; mkdir -p "$LOG"
visible_gpus                          # exported, so every stage below sees the same GPUs
mapfile -t GPUS < <(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep .)
G=${#GPUS[@]}
CUR=start
step() { CUR=$1; echo "== $L: $1  $(date)"; }
# any failing stage stops the run with that stage's exit code and says where its log is
trap 'rc=$?; echo "FAILED (exit $rc): $L at step \"$CUR\"; see the logs in $LOG/" >&2; exit $rc' ERR

if [ ! -f "$P1_WORK_DIR/$l/audio.csv" ]; then
  step audio; PLANG=$L J=0 NJ=1 bash scripts/01_audio.sh > "$LOG/audio.log" 2>&1
  PLANG=$L STAGE=audio bash scripts/merge.sh > "$LOG/merge_audio.log" 2>&1
fi
step asr; PLANG=$L J=0 NJ=1 bash scripts/02_asr.sh > "$LOG/asr.log" 2>&1           # all visible GPUs
step lid                                                                       # one slice per GPU
pids=(); for g in $(seq 0 $((G - 1))); do
  CUDA_VISIBLE_DEVICES=${GPUS[$g]} PLANG=$L J=$g NJ=$G bash scripts/03_lid.sh > "$LOG/lid_$g.log" 2>&1 & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
PLANG=$L STAGE="asr lid draw" bash scripts/merge.sh > "$LOG/merge_asr_lid_draw.log" 2>&1
if [ -d weights/byt5_$l/byt5_best ] && [ ! -f weights/byt5_$l/byt5_best/model.safetensors ]; then   # configs in git, weights not fetched
  echo "weights/byt5_$l/byt5_best/model.safetensors is missing: run python fetch_large_files.py at the repository root" >&2; exit 1
fi
if [ ! -d weights/byt5_$l ]; then
  step "corrector training"; CUDA_VISIBLE_DEVICES=${GPUS[0]} PLANG=$L bash scripts/train_byt5.sh > "$LOG/train_byt5.log" 2>&1
fi
step byt5; PLANG=$L J=0 NJ=1 bash scripts/04_post_asr.sh > "$LOG/byt5.log" 2>&1    # all visible GPUs
PLANG=$L STAGE="byt5 report" bash scripts/merge.sh > "$LOG/merge_byt5_report.log" 2>&1
CONF=$(python -c "from include import config as C; c = C.LANGUAGES['$L']['conf']; print('' if c is None else c)")
if [ -z "$CONF" ]; then
  echo "stopping before the manifest: no confidence threshold for $L in include/config.py (LANGUAGES['$L']['conf'])."
  echo "Read the report's confidence plot (confidence_by_quantile.png), set the threshold there, and rerun: bash src/run_language.sh $L"
  exit 0
fi
echo "using the confidence threshold from include/config.py: $CONF"
step manifest; CONF= PLANG=$L STAGE=manifest bash scripts/merge.sh > "$LOG/manifest.log" 2>&1   # no override: manifest.py reads the same config value
bash scripts/run_romanize.sh "$L"
step done
