#!/bin/bash
# resources: 16 CPUs, 1 GPU, 96G RAM
# time limit: 02:00:00
# Track P model (README P1 / P5): MuRIL boundary features, pretrain, fine-tune, evaluate. Code synced by pgoal_sync.sh to
# $W/prosody_goal/code; labels read from $W/prosody_goal/p_align/labels/<set>/shard_*.boundaries.jsonl; everything written
# under $W/prosody_goal/p_model (docs/cluster/cluster.md). Code: p_model.py beside this file.
#
#   smoke      submit -q debug -l walltime=00:30:00 -N pgoal_pm_smoke -v MODE=smoke eval/experiments/prosody_goal/cluster_p_model.sh
#              SETS defaults to rasa_hi+mucs_hi. Featurize 2 shards x LIMIT utterances (default 200) into $OUT/smoke, 2 epochs of both
#              models, evaluate (bootstrap 200; a smoke with no test rows prints so and passes)
#   featurize  submit -l walltime=01:00:00 -N pgoal_pm_feat -v MODE=featurize ...   frozen MuRIL over every shard; resumable (rerun)
#   pretrain   submit -l walltime=01:30:00 -N pgoal_pm_pre  -v MODE=pretrain ...    transformer, then the MLP ablation, on all train rows
#   finetune   submit -l walltime=00:30:00 -N pgoal_pm_ft   -v MODE=finetune,UTTS=<file> ...   UTTS: the filter's list, one utterance id per line
#   evaluate   submit -l walltime=00:45:00 -N pgoal_pm_eval -v MODE=evaluate ...    P5 on the test split: $OUT/eval/p5.json + verdict lines
# Variables (-v, comma-separated): MODE, TAGGER (tagger checkpoint folder: model.pt, meta.json, tokenizer; required for featurize
# and smoke), ENCODER (MuRIL folder, default $R/tagger_heads_a100/muril-base-cased), SETS (a+b), LIMIT, EPOCHS, UTTS, CORPORA, BOOT.
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
set -euo pipefail
W=${W:-/path/to/workdir/member_a}
R=/path/to/workdir
CODE=${CODE:-$W/prosody_goal/code}
LABELS=${LABELS:-$W/prosody_goal/p_align/labels}
OUT=${OUT:-$W/prosody_goal/p_model}
ENCODER=${ENCODER:-$R/tagger_heads_a100/muril-base-cased}
MODE=${MODE:-smoke}; SETS=${SETS:-}
if [ "$MODE" = smoke ]; then SETS=${SETS:-rasa_hi+mucs_hi}; fi                                                       # the smoke covers a studio set and MUCS
SETS=${SETS//+/,}
mkdir -p "$W/logs" "$OUT" "$W/cache/tmp"
LOG="$W/logs/pgoal_p_model_${MODE}_${JOB_ID:-nojob}.log"
exec > >(tee -a "$LOG") 2>&1
echo "mode=$MODE job=${JOB_ID:-} host=$(hostname) log=$LOG out=$OUT sha=$(cat "$CODE/.synced_sha" 2>/dev/null || echo unknown) $(date -Is)"
if [ -z "${JOB_ID:-}" ]; then echo "this script runs inside a batch job (submit), never on a login node"; exit 2; fi

set +u                                                                         # conda's activate.d scripts read unset variables
source /etc/profile.d/modules.sh; module load cuda/13.0
source /path/to/anaconda3/etc/profile.d/conda.sh
conda activate /path/to/anaconda3/envs/main
source /path/to/workdir/tagger_heads_a100/.venv/bin/activate     # transformers 4.57.6 first on the path
set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PGOAL_WORKSPACE=$W/prosody_goal PYTHONPATH=$CODE OMP_NUM_THREADS=4 TMPDIR=$W/cache/tmp XDG_CACHE_HOME=$W/cache/xdg HF_HOME=$W/cache/hf
cd "$CODE"
python -c "import torch, transformers, scipy; print('torch', torch.__version__, 'transformers', transformers.__version__, 'cuda', torch.cuda.is_available())"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

PM="python -m eval.experiments.prosody_goal.p_model"
S=${SETS:+--sets $SETS}
TAGGER=${TAGGER:-/path/to/workdir/member_a/tagger_v5/runs/e2_v5_plus_v1}   # the promoted tagger (docs/components/tagger.md)
need_tagger() { [ -d "$TAGGER" ] || { echo "TAGGER folder missing: $TAGGER"; exit 2; }; }
featurize() {                                                                 # $1 feats folder, $2.. extra
  local dest=$1; shift
  need_tagger
  $PM featurize --labels "$LABELS" --out "$dest" --tagger "$TAGGER" --encoder "$ENCODER" $S "$@"
}
pretrain() {                                                                  # $1 feats, $2 ckpt root, $3.. extra
  local f=$1 c=$2; shift 2
  $PM pretrain --labels "$LABELS" --feats "$f" --out "$c/pre_p" --arch transformer $S "$@"
  $PM pretrain --labels "$LABELS" --feats "$f" --out "$c/pre_mlp" --arch mlp $S "$@"
}
evaluate() {                                                                  # $1 feats, $2 ckpt root, $3 out, $4.. extra
  local f=$1 c=$2 o=$3; shift 3
  $PM evaluate --labels "$LABELS" --feats "$f" --pre "$c/pre_p" --mlp "$c/pre_mlp" ${FT:+--ft "$c/ft_p"} --out "$o" $S \
    ${CORPORA:+--corpora "$CORPORA"} --device cuda "$@"
}

case "$MODE" in
  smoke)
    featurize "$OUT/smoke/feats" --max-shards 2 --limit "${LIMIT:-200}"
    pretrain "$OUT/smoke/feats" "$OUT/smoke/ckpt" --epochs 2 --limit "${LIMIT:-200}"
    evaluate "$OUT/smoke/feats" "$OUT/smoke/ckpt" "$OUT/smoke/eval" --boot 200
    ;;
  featurize)
    featurize "$OUT/feats"
    ;;
  pretrain)
    pretrain "$OUT/feats" "$OUT/ckpt" --epochs "${EPOCHS:-25}"
    ;;
  finetune)
    [ -f "${UTTS:-}" ] || { echo "UTTS=<file of utterance ids> is required"; exit 2; }
    $PM finetune --labels "$LABELS" --feats "$OUT/feats" --init "$OUT/ckpt/pre_p" --utts "$UTTS" --out "$OUT/ckpt/ft_p" $S --epochs "${EPOCHS:-15}"
    ;;
  evaluate)
    if [ -f "$OUT/ckpt/ft_p/model.pt" ]; then FT=1; fi
    evaluate "$OUT/feats" "$OUT/ckpt" "$OUT/eval" --boot "${BOOT:-10000}"
    ;;
  *) echo "unknown MODE=$MODE (smoke | featurize | pretrain | finetune | evaluate)"; exit 2 ;;
esac
echo "done mode=$MODE $(date -Is)"
