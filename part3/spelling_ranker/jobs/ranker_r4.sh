#!/bin/bash
# resources: 8 CPUs, 1 GPU, 64G RAM
# time limit: 03:00:00
# Same as ranker.sh with LoRA rank 4 (RANK). Reuses the decisions ranker.sh already wrote in work/; the PLL baseline is not re-run.
set -o pipefail
R=/path/to/workdir; A=$R/member_b; W=$A/ranker_head; PY=$A/envs/eval/bin/python
TAGGER=$A/rime-train/out/models/v1/models/V2_s1234; K=${RANK:-4}; OUT=$W/out/spell_r$K; D=$W/work; T=$W/type_choice
export ENCODER=$A/models/muril-base-cased PYTHONPATH=$A/holy/rime HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
source /etc/profile.d/modules.sh 2>/dev/null || true; module load cuda/12.6 2>/dev/null || true
mkdir -p $OUT; cd $W/train; date; hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$PY train.py train $TAGGER $OUT --rank $K --train $D/spell_hi_train.jsonl $D/spell_ta_train.jsonl --dev $D/spell_hi_dev.jsonl $D/spell_ta_dev.jsonl --steps ${STEPS:-20000} --bs 32 --group lang || exit 1
for f in spell_hi_dev spell_ta_dev agent; do echo "== $f"; $PY train.py eval $TAGGER $OUT --dev $D/$f.jsonl --group lang; done
$PY train.py train $TAGGER $W/out/type_r$K --rank $K --train $T/choices_train.jsonl --dev $T/choices_heldout.jsonl --steps ${TSTEPS:-5000} --bs 64 --eval_every 1000 --group group || exit 1
echo "== type heldout"; $PY train.py eval $TAGGER $W/out/type_r$K --dev $T/choices_heldout.jsonl --group group
date
