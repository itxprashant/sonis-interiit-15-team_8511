#!/bin/bash
# Runs eval/runner/part2_voice.py in Part 2's Python env: called by the bench's tts stage (TTS_VOICE=part2) and holy.sh's preflight
# (--check). Part 2's own jobs/env.sh is not sourced (it cd's into their folder and writes temp files there); this sets up what its
# use_omni gives: cuda/13.0, their python (a venv over their conda env), their code first on PYTHONPATH, their W (their common.py
# finds the models under it). python -P keeps eval/runner off sys.path, so none of our module names shadows theirs; -B writes no bytecode into their folder. Caches and temp
# files stay in ours (holy.sh cache_env). Needs P2C, P2_PY, P2_W (cluster.env).
set -eo pipefail
trap 'echo "!!!! eval/jobs/part2_voice.sh: line $LINENO failed (rc $?)" >&2' ERR    # set -e alone would exit without a word
: "${P2C:?set P2C (cluster.env)}" "${P2_PY:?set P2_PY (cluster.env)}" "${P2_W:?set P2_W (cluster.env)}"
[ -x "$P2_PY" ] || { echo "!!!! P2_PY=$P2_PY is not an executable python (cluster.env)" >&2; exit 1; }
source /etc/profile.d/modules.sh 2>/dev/null || true
module unload cuda/12.6 2>/dev/null || true; module load cuda/13.0 2>/dev/null || true
LD_LIBRARY_PATH=$(printf %s "${LD_LIBRARY_PATH:-}" | tr : '\n' | { grep -v '12\.6' || true; } | paste -sd: -); export LD_LIBRARY_PATH   # empty or 12.6-only: grep finds nothing, not an error
home=$(sed -n 's/^home = //p' "$(dirname "$P2_PY")/../pyvenv.cfg" 2>/dev/null || true)                 # no pyvenv.cfg: P2_PY is not a venv, nothing to add
export PATH="$(dirname "$P2_PY")${home:+:$home}:$PATH" PYTHONPATH="$P2C" W="$P2_W" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec "$P2_PY" -B -P -u "$(cd "$(dirname "$0")/.." && pwd)/runner/part2_voice.py" "$@"
