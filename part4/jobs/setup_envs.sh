#!/bin/bash
# Build the two Part 4 environments on Linux, from the repository's pinned requirement files (README section 1):
#   .venv                core: naturalness, speaker similarity, scoring (Python 3.14; CPU torch by default)
#   pronunciation/.venv  pronunciation scorer and its baselines (Python 3.11)
# From the part4 folder:
#   bash jobs/setup_envs.sh              # environments only
#   bash jobs/setup_envs.sh --prefetch   # then download every pinned checkpoint (tools/prefetch_models.py)
# Interpreters: $PY_CORE (default python3.14) and $PY_PRON (default python3.11). Torch wheels come from $TORCH_INDEX
# (default the CPU index; use a CUDA index for GPU runs). Existing environments are reused. The IndicConformer model is
# gated: accept its terms on the Hugging Face Hub and log in (`hf auth login`) before --prefetch.
set -euo pipefail
cd "$(dirname "$0")/.."
PY_CORE=${PY_CORE:-python3.14}
PY_PRON=${PY_PRON:-python3.11}
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cpu}
pin() { grep -E "^$1==" "$2" | head -1 | cut -d' ' -f1; }      # e.g. torch==2.14.1, read from the requirement file
TORCH_CORE=$(pin torch requirements.txt)
TORCH_PRON=$(pin torch pronunciation/requirements.txt)
# the two --no-deps installs the README gives (section 1.1 and 1.2); checked against requirements.txt's comments
TORCHAUDIO=torchaudio==2.11.1
SPEECHBRAIN="speechbrain==1.1.2 HyperPyYAML==1.2.3 ruamel.yaml==0.18.17 ruamel.yaml.clib==0.2.15"
grep -q "$TORCHAUDIO" requirements.txt && grep -q "speechbrain==1.1.2" requirements.txt \
  || { echo "requirements.txt no longer names $TORCHAUDIO / speechbrain==1.1.2: update jobs/setup_envs.sh"; exit 1; }

echo "== core environment (.venv, $($PY_CORE --version), $TORCH_CORE)"
[ -x .venv/bin/python ] || "$PY_CORE" -m venv .venv
.venv/bin/python -m pip install -q "$TORCH_CORE" --index-url "$TORCH_INDEX"
.venv/bin/python -m pip install -q -r requirements.txt
.venv/bin/python -m pip install -q --no-deps "$TORCHAUDIO" --index-url "$TORCH_INDEX"
.venv/bin/python -m pip install -q --no-deps --target data/speaker_similarity/pylibs $SPEECHBRAIN

echo "== pronunciation environment (pronunciation/.venv, $($PY_PRON --version), $TORCH_PRON)"
[ -x pronunciation/.venv/bin/python ] || "$PY_PRON" -m venv pronunciation/.venv
pronunciation/.venv/bin/python -m pip install -q "$TORCH_PRON" --index-url "$TORCH_INDEX"
pronunciation/.venv/bin/python -m pip install -q -r pronunciation/requirements.txt

.venv/bin/python -c "import torch, torchaudio, transformers; print('core', torch.__version__, torchaudio.__version__, transformers.__version__)"
pronunciation/.venv/bin/python -c "import torch, transformers; print('pronunciation', torch.__version__, transformers.__version__)"

if [ "${1:-}" = "--prefetch" ]; then
  .venv/bin/python tools/prefetch_models.py --group core
  pronunciation/.venv/bin/python tools/prefetch_models.py --group pron
fi
echo "done"
