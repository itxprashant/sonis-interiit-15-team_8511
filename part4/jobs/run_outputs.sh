#!/bin/bash
# The Part 4 outputs in one command, on Linux, from the part4 folder: the frozen system and the three baselines on the
# released manifest and seed, then outputs.zip and outputs_hash.txt (scoring/make_part4_outputs.py).
#   bash jobs/run_outputs.sh <released manifest.csv> <released seed> [output folder, default outputs]
# <released manifest.csv> is the pooled manifest of the other teams' sets: python -m scoring.pool_manifests (README 3.5).
# Writes <out>/part4/system/, <out>/part4/baseline/, <out>/outputs.zip, <out>/outputs_hash.txt.
# Needs the environments of jobs/setup_envs.sh ($CORE_ENV, default .venv; $PRON_ENV, default pronunciation/.venv) and
# every checkpoint in the caches (jobs/setup_envs.sh --prefetch): it checks them first and stops if one is missing,
# then runs offline ($OFFLINE=1, the default). CPU; about 10 s per clip on 16 cores (system and baselines together).
# $P4_CODE_COMMIT, when set, is passed as --code_commit and recorded as the code commit in both run_info.json files. On
# release day set it to the frozen commit named at the top of the team freeze.txt:
#   P4_CODE_COMMIT=<frozen commit> bash jobs/run_outputs.sh <released manifest.csv> <released seed>
set -euo pipefail
[ $# -ge 2 ] || { echo "usage: bash jobs/run_outputs.sh <released manifest.csv> <released seed> [output folder]"; exit 2; }
MANIFEST=$(realpath "$1"); SEED=$2; OUT=$(realpath -m "${3:-outputs}")
cd "$(dirname "$0")/.."
CORE=${CORE_ENV:-.venv}/bin/python
PRON=${PRON_ENV:-pronunciation/.venv}/bin/python
[ -f "$MANIFEST" ] || { echo "no manifest at $MANIFEST"; exit 2; }
[[ "$SEED" =~ ^[0-9]+$ ]] || { echo "the seed must be a nonnegative integer"; exit 2; }
if [ "${OFFLINE:-1}" = "1" ]; then export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1; fi
export PYTHONUNBUFFERED=1
echo "== checking the cached checkpoints"
"$CORE" tools/prefetch_models.py --group core --check
"$PRON" tools/prefetch_models.py --group pron --check
echo "== system and baselines -> $OUT"
if [ -n "${P4_CODE_COMMIT:-}" ]; then
    echo "code commit recorded in run_info.json: $P4_CODE_COMMIT (from P4_CODE_COMMIT)"
else
    echo "P4_CODE_COMMIT is not set: run_info.json records the commit git finds here, or null outside a git repository"
fi
"$CORE" -m scoring.make_part4_outputs --input_manifest "$MANIFEST" --seed "$SEED" --output_dir "$OUT/part4" \
    --zip "$OUT/outputs.zip" --pron_python "$PRON" --no_lock ${P4_CODE_COMMIT:+--code_commit "$P4_CODE_COMMIT"}
echo "outputs.zip SHA-256: $(cat "$OUT/outputs_hash.txt")"
