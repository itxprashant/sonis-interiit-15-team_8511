#!/bin/bash
# resources: 16 CPUs, 1 GPU, 128G RAM
# time limit: 01:00:00
# Bhojpuri questionnaire answers: every model in MODELS answers the Bhojpuri questions (eval/experiments/bhojpuri/questionnaire.py)
# through the study's answer job (vLLM, greedy + 3 samples at T = 0.8, seed 4). Code: the synced copy in CODE; output OUT/<model>/answers.jsonl.
#   submit -o <log> -e <log> -v MODELS=gemma4_e4b+sarvam,OUT=<dir>[,SELECT=<regex>] eval/experiments/bhojpuri/q_answer.sh
# MODELS is joined by '+' (batch splits -v on commas).
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
set -o pipefail
W=${W:-/path/to/workdir/member_a}
R=/path/to/workdir; M=$R/models; A=$R/member_b               # read-only: shared models, Member B's envs
CODE=${CODE:-$W/bho_test/code}; cd "$CODE"
OUT=${OUT:-$W/bho_test/out/questionnaire}; MODELS=${MODELS:-gemma4_e4b+sarvam}
if [ "${SMOKE:-0}" = "1" ]; then                                                 # 14 records: numbers, two sheet rows, a time probe, a fraction
  SELECT='bho\|(num\|bho\.num\.(7|22|100|1250)|sheet\|bho\.sheet\.(unit_km|currency_major)|P\|bho\.time\.p00|cls\|bho\.fraction\.c05)(\|s)?$'
fi
TORCH_PY=${TORCH_PY:-$A/envs/eval/bin/python}
VLLM_ENV=${VLLM_ENV:-/path/to/vllm-env}
C=$W/cache; mkdir -p $C/tmp "$OUT"
export VLLM_CACHE_ROOT=$C/vllm TORCHINDUCTOR_CACHE_DIR=$C/inductor TRITON_CACHE_DIR=$C/triton XDG_CACHE_HOME=$C/xdg TMPDIR=$C/tmp
export HF_HOME=$C/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONPATH=$CODE OMP_NUM_THREADS=8
export PATH="$VLLM_ENV/bin:$PATH"                                                # ninja for torch inductor
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
source /etc/profile.d/modules.sh 2>/dev/null || true
module unload cuda/13.0 2>/dev/null || true; module load cuda/12.6 2>/dev/null || true
for d in /usr/local/cuda-12.6/lib64 /apps/cuda/12.6/lib64; do [ -d $d ] && export LD_LIBRARY_PATH=$d:${LD_LIBRARY_PATH:-}; done
cat > "$OUT/manifest.json" <<EOF
{"models": {"sarvam": "$M/sarvam-m", "gemma4_e4b": "$M/gemma-4-e4b-it", "env_vllm": "$VLLM_ENV/bin/python"}, "data": {}}
EOF
export RESEARCH_MANIFEST=$OUT/manifest.json
date; hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "sha $(cat .synced_sha 2>/dev/null) OUT=$OUT MODELS=$MODELS SELECT=${SELECT:-all}"
"$TORCH_PY" -c "from eval.experiments.bhojpuri.questionnaire import records; print('records', len(records()))" || { echo "!!!! preflight failed"; exit 1; }
FAILED=()
for m in ${MODELS//+/ }; do
  echo "==== $m $(date +%T)"
  test -e "$($TORCH_PY -c "import json;print(json.load(open('$OUT/manifest.json'))['models']['$m'])")" || { echo "!!!! no model dir for $m"; FAILED+=($m); continue; }
  if [ -n "${SELECT:-}" ]; then
    "$TORCH_PY" -u -m eval.experiments.bhojpuri.q_job answer --model "$m" --out "$OUT" --select "$SELECT" || FAILED+=($m)
  else
    "$TORCH_PY" -u -m eval.experiments.bhojpuri.q_job answer --model "$m" --out "$OUT" || FAILED+=($m)
  fi
done
echo "failed models: ${FAILED[*]:-none}"; date
[ ${#FAILED[@]} -eq 0 ]
