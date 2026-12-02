#!/bin/bash
# resources: 8 CPUs, 1 GPU, 64G RAM
# time limit: 06:00:00
# Spelling ranker: IndicXlit top 8 for the typed spellings -> decisions -> LoRA + scoring head on the tagger's MuRIL -> tests.
set -o pipefail
R=/path/to/workdir; A=$R/member_b; W=$A/ranker_head; PY=$A/envs/eval/bin/python
TAGGER=$A/rime-train/out/models/v1/models/V2_s1234; OUT=$W/out/spell_v1; D=$W/work
export ENCODER=$A/models/muril-base-cased PYTHONPATH=$A/holy/rime HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
source /etc/profile.d/modules.sh 2>/dev/null || true; module load cuda/12.6 2>/dev/null || true
mkdir -p $D $OUT; cd $W/train; date; hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; cat $A/holy/rime/.synced_sha
for l in hi ta; do
  $PY cands.py $A/models/indicxlit $D $l $W/spell_pack/romans_$l.txt || exit 1
  $PY prep_spell.py $l $D/cands_$l.jsonl $D/spell_$l ${CAP:-400000} <(zcat $W/spell_pack/sents_$l.jsonl.gz) || exit 1
done
$PY prep_spell.py agent $D/cands_hi.jsonl $D/agent.jsonl $W/spell_pack/agent.json || exit 1
$PY train.py train $TAGGER $OUT --train $D/spell_hi_train.jsonl $D/spell_ta_train.jsonl --dev $D/spell_hi_dev.jsonl $D/spell_ta_dev.jsonl --steps ${STEPS:-20000} --bs 32 --group lang || exit 1
for f in spell_hi_dev spell_ta_dev agent; do echo "== $f"; $PY train.py eval $TAGGER $OUT --dev $D/$f.jsonl --group lang --pll $A/models/muril-base-cased; done
T=$W/type_choice
if [ -f $T/choices_train.jsonl ]; then
  $PY train.py train $TAGGER $W/out/type_v1 --train $T/choices_train.jsonl --dev $T/choices_heldout.jsonl --steps ${TSTEPS:-5000} --bs 64 --eval_every 1000 --group group || exit 1
  echo "== type heldout"; $PY train.py eval $TAGGER $W/out/type_v1 --dev $T/choices_heldout.jsonl --group group --pll $A/models/muril-base-cased
else echo "!!!! no type-choice data at $T: type adapter skipped"; fi
date
