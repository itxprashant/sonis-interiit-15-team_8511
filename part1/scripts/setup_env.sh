#!/bin/bash
# Build the Part 1 environment on Linux from the pinned requirement files (README "Requirements" and "Installation"):
#   .venv       the pipeline: Python 3.13, requirements.txt, torch/torchaudio from $TORCH_INDEX (CUDA 12.8 build by default)
#   .venv-vllm  only with --vllm: the Gemma server for re-labelling romanization (requirements-vllm.txt; not needed to
#               apply the shipped lexicons)
# and write env_local.sh (git-ignored, absolute paths of this machine), the P1_ENV_SETUP file that activates .venv for
# every stage script (scripts/env.sh sources it):
#   export P1_ENV_SETUP=$PWD/env_local.sh
# From the part1 folder:
#   bash scripts/setup_env.sh                    # the pipeline environment, then the unit tests in it
#   bash scripts/setup_env.sh --vllm             # also the vLLM environment (sets P1_VLLM_PYTHON in env_local.sh)
#   bash scripts/setup_env.sh --models           # also download the pinned public checkpoints (tools/download.py models)
# Interpreters: $PY (default python3.13), $PY_VLLM (default python3.10). Torch wheels: $TORCH_INDEX (default the CUDA 12.8
# index; https://download.pytorch.org/whl/cpu for a CPU-only machine, enough for stages 1, 5-7 and the tests).
# --models needs `hf auth login` after accepting the terms of the gated models (README "Models and data"). The Vaani pool
# is large and is fetched separately: python tools/download.py vaani Bhojpuri
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3.13}
PY_VLLM=${PY_VLLM:-python3.10}
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}
VLLM=0; MODELS=0
for arg in "$@"; do
  case "$arg" in
    --vllm) VLLM=1 ;;
    --models) MODELS=1 ;;
    *) echo "usage: bash scripts/setup_env.sh [--vllm] [--models]" >&2; exit 2 ;;
  esac
done
pin() { grep -E "^$1==" "$2" | head -1 | cut -d' ' -f1; }        # e.g. torch==2.11.0, read from the requirement file
TORCH=$(pin torch requirements.txt); TORCHAUDIO=$(pin torchaudio requirements.txt)
[ -n "$TORCH" ] && [ -n "$TORCHAUDIO" ] || { echo "requirements.txt pins no torch/torchaudio" >&2; exit 1; }
"$PY" -c "import sys; sys.exit(0 if sys.version_info[:2] == (3, 13) else 1)" \
  || { echo "the pipeline needs Python 3.13; set PY to a python3.13 interpreter" >&2; exit 2; }

echo "== pipeline environment (.venv, $("$PY" --version), $TORCH, $TORCHAUDIO from $TORCH_INDEX)"
[ -x .venv/bin/python ] || "$PY" -m venv .venv
.venv/bin/python -m pip install -q "$TORCH" "$TORCHAUDIO" --index-url "$TORCH_INDEX"
.venv/bin/python -m pip install -q -r requirements.txt
.venv/bin/python -c "import torch, torchaudio, transformers; print('pipeline', torch.__version__, torchaudio.__version__, transformers.__version__, 'cuda' if torch.cuda.is_available() else 'cpu')"

{
  echo "# written by scripts/setup_env.sh on $(date +%F); the P1_ENV_SETUP file of this machine (not in git)"
  echo "source \"$(pwd)/.venv/bin/activate\""
} > env_local.sh

if [ "$VLLM" = 1 ]; then
  echo "== vLLM environment (.venv-vllm, $("$PY_VLLM" --version)), only for re-labelling romanization"
  [ -x .venv-vllm/bin/python ] || "$PY_VLLM" -m venv .venv-vllm
  .venv-vllm/bin/python -m pip install -q -r requirements-vllm.txt
  .venv-vllm/bin/python -c "import vllm; print('vllm', vllm.__version__)"
  echo "export P1_VLLM_PYTHON=\"$(pwd)/.venv-vllm/bin/python\"" >> env_local.sh
fi

if [ "$MODELS" = 1 ]; then
  echo "== pinned public checkpoints -> ${P1_MODELS_DIR:-models}/"
  .venv/bin/python tools/download.py models
fi

echo "== unit tests in the new environment (CPU, no model)"
.venv/bin/python -m tests.test_core | tail -1
echo "done. Before running the pipeline:  export P1_ENV_SETUP=$(pwd)/env_local.sh"
