#!/bin/bash
# 1 A100, ~1-2 h. Spelling rules + ByT5 corrector for a new language, from its human-transcribed clips:
#   data (speaker split) -> spelling rules -> ByT5 trained twice (from google/byt5-small and from the Bhojpuri
#   corrector; recipe: 8 epochs max, batch 8, lr 3e-4, early stopping on dev loss) -> change cap chosen on dev
#   for each -> the run with the lower dev WER is installed as weights/byt5_<language>/.
# Needs <P1_WORK_DIR>/<language>/{audio,asr}.csv. Run before scripts/04_post_asr.sh.
#   PLANG=Maithili bash scripts/train_byt5.sh                 (1 GPU, 4 CPUs, 64 GB RAM)
cd "$(dirname "$0")/.." && source scripts/env.sh || exit 1
need PLANG
B=$P1_WORK_DIR/${PLANG,,}/byt5_training
# EVAL_ONLY=1: both correctors are already trained in $B/work_*/ (byt5_best, byt5_pred.csv); only evaluate + select.
if [ "${EVAL_ONLY:-0}" != 1 ]; then
python -u src/post_asr/byt5_training/make_data.py --language "$PLANG" || exit 1
for W in work_scratch work_from_bhojpuri; do python -u src/post_asr/byt5_training/pipeline.py prep $B/data.csv --work $B/$W || exit 1; done
python -u src/post_asr/byt5_training/train_byt5.py --work $B/work_scratch --init $P1_MODELS_DIR/byt5-small || exit 1
python -u src/post_asr/byt5_training/train_byt5.py --work $B/work_from_bhojpuri --init weights/byt5_bhojpuri/byt5_best || exit 1
fi
for W in work_scratch work_from_bhojpuri; do python -u src/post_asr/byt5_training/pipeline.py evaluate $B/data.csv --work $B/$W || exit 1; done
python -u src/post_asr/byt5_training/select_best.py --language "$PLANG"
rc=$?; echo "exit $rc $(date)"; exit $rc
