#!/bin/bash
# resources: 16 CPUs, 1 GPU, 96G RAM
# time limit: 04:00:00
: "${JOB_ID:=local}"
# Final spelling ranker: LoRA r16 (query, value) on UNTRAINED MuRIL-large + frequency features, frequency-sorted top 6 (fq_k6 recipe).
# submit -v O=final_lora16_large final.sh
A=/path/to/workdir/member_b; T=$A/translit_final; B=$A/translit_abl2; PY=$A/envs/eval/bin/python
export BASE_ENC=/path/to/workdir/member_a/models/encoders/muril-large-cased
export PYTHONPATH=$T/rime_pin HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
source /etc/profile.d/modules.sh 2>/dev/null || true; module load cuda/12.6 2>/dev/null || true
O=${O:-final_lora16_large}
cd $B || exit 1; date; hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
mkdir -p runs/$O; $PY -u abl4.py lora16_large runs/$O --data $T/data/final --tagger none --models none --table $B/freq_table.json.gz --k 6 --feat 1 --sort 1 --seed 2 --steps 20000 --bs 32 --hours 3.2 > logs/$O.$JOB_ID.log 2>&1; echo $O exit $?; date
