#!/bin/bash
# resources: 16 CPUs, 1 GPU, 64G RAM
# time limit: 02:00:00
# One round of the name-path study (README) on a cluster GPU node, IndicXlit on the GPU: the lexicon held-out arms, the probes, the
# dev-R lexicon check, the dev-R end-to-end run and the dev-R probe part. Inputs under $RIME/outputs (sync.sh never deletes them):
# outputs/name_path/devr_tune_c3, outputs/gazetteer_v1_merged, outputs/wiki_lists/gazetteer_wd. Logs to $W/name_path/<TAG>/.
#   smoke: submit -q debug -l walltime=00:30:00 -v RIME=$W/rime_np,TAG=r8_smoke,NEVAL=60,STEPS=lex frontend/experiments/name_path/jobs/round.sh
#   full:  submit -v RIME=$W/rime_np,TAG=r8 frontend/experiments/name_path/jobs/round.sh
# STEPS (default all of lex,probes,devr_lex,e2e,devr; devr_lex_g,e2e_g read the GEMMA=<_work> tables) picks steps; STFIX=<folder with l12.py> SENSE=<L12 weights> adds the L12 St / Dr check.
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
set -o pipefail
CLUSTER_ROOT=${JOB_WORKDIR:?submit from the repo root}
source "$CLUSTER_ROOT/cluster.env" && source "$CLUSTER_ROOT/shared/jobs/common.sh" || { echo "!!!! cluster.env or common.sh missing in $CLUSTER_ROOT"; exit 1; }
RIME=${RIME:-$W/rime_np}; TAG=${TAG:-round}; NEVAL=${NEVAL:-1500}; STEPS=${STEPS:-lex,probes,devr_lex,e2e,devr}
STEPS=${STEPS//+/,}                    # submit -v cannot carry a comma: STEPS=lex+devr_lex_g+e2e_g
O=$W/name_path/$TAG; mkdir -p $O; cd "$RIME" || exit 1
PY=${PY:-$TORCH_PY}; X=$XLIT_MODEL_DIR; RUN=outputs/name_path/devr_tune_c3
cache_env
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONPATH=$RIME
export SENSE_LORA=${SENSE_LORA:-$W/short_sense_pair/weights_lora} FB_LLM=${FB_LLM:-$M/gemma-4-e4b-it}   # build_frontend's defaults (eval/jobs/holy.sh)
for d in /usr/local/cuda-12.6/lib64 /apps/cuda/12.6/lib64; do [ -d $d ] && export LD_LIBRARY_PATH=$d:${LD_LIBRARY_PATH:-}; done
umask 077
cuda_uuid_to_index
date; hostname; nvidia-smi -L; echo "sha $(cat .synced_sha 2>/dev/null) TAG=$TAG NEVAL=$NEVAL STEPS=$STEPS"
$PY -c "import rapidfuzz, indic_transliteration, torch; print('cuda', torch.cuda.is_available())" || { echo "FAIL: env"; exit 1; }
for f in $RUN/items.json outputs/gazetteer_v1_merged outputs/wiki_lists/gazetteer_wd "$X"; do test -e "$f" || { echo "FAIL: no $f"; exit 1; }; done
step() { local name=$1; shift; case ",$STEPS," in *",$name,"*) ;; *) return 0 ;; esac
  echo "==== $name $(date +%T)"; "$@" > $O/$name.log 2>&1; echo "==== $name exit $? $(date +%T)"; }
step lex      $PY -m frontend.experiments.name_path.lexicon --xlit-dir "$X" --device cuda --n-eval $NEVAL --world hi \
                ${GEMMA:+--gemma-work $GEMMA} ${GUARD:+--guard}      # GEMMA=<spell_names _work folder>: the Gemma gap-fill arms; GUARD=1: round 11
step probes   $PY -m frontend.experiments.name_path.probe --xlit-dir "$X" --device cuda --parts probes
step devr_lex $PY -m frontend.experiments.name_path.lexicon --xlit-dir "$X" --device cuda --devr $RUN
step e2e      $PY -m frontend.experiments.name_path.devr_e2e --run $RUN --xlit-dir "$X" --device cuda \
                --lexicon outputs/name_path/lexicon.json --phrases outputs/name_path/phrases.json
step devr     $PY -m frontend.experiments.name_path.probe --xlit-dir "$X" --device cuda --parts devr
step devr_lex_g $PY -m frontend.experiments.name_path.lexicon --xlit-dir "$X" --device cuda --devr $RUN \
                --lexicon-file outputs/name_path/lexicon_gemma.json
step e2e_g    $PY -m frontend.experiments.name_path.devr_e2e --run $RUN --xlit-dir "$X" --device cuda \
                --lexicon outputs/name_path/lexicon_gemma.json --phrases outputs/name_path/phrases_gemma.json
step tags     $PY -m frontend.experiments.name_path.tag_check --ckpt ${TAGGER_DIR:-$W/final_v7/runs/C3/ckpt_8000.pt} --xlit-dir "$X" \
                --mlm $MURIL_DIR --encoder $MURIL_DIR --device cuda     # only with STEPS=tags (tag_check.py): SENSE_LORA, FB_LLM below
if [ -n "${STFIX:-}" ]; then
  echo "==== l12 $(date +%T)"; RIME=$RIME STFIX=$STFIX SENSE=${SENSE:?} DEV=cuda $PY $STFIX/l12.py > $O/l12.log 2>&1; echo "==== l12 exit $? $(date +%T)"
fi
cp -p outputs/name_path/*.json outputs/name_path/*.jsonl $O/ 2>/dev/null
chmod -R o-rwx $O
ls -la $O; date
