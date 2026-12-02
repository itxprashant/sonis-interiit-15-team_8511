#!/usr/bin/env bash
# Create the three Python environments of Part 2 (virtual environments) and print the variables to export.
#
#   bash scripts/setup_envs.sh [ENV_ROOT] [--python313 PY] [--python310 PY] [--cpu-torch]
#
#   ENV_ROOT      where the environments are created (default: <repo>/envs) -> ENV_ROOT/{main,denoise,seedvc}
#   --python313   a Python 3.13 interpreter (default: python3.13)       main and Seed-VC environments
#   --python310   a Python 3.10 interpreter (default: python3.10)       DeepFilterNet environment
#   --cpu-torch   install the CPU build of torch 2.11.0 instead of the CUDA 12.8 build (unit tests only)
#
#   main     requirements.txt         (torch 2.11.0 cu128, OmniVoice 0.2.1, transformers 5.16.1, ...)   steps 1,2,4,5,6
#   denoise  requirements-denoise.txt (torch 2.0.1 CPU, deepfilternet 0.5.6)                            step 0
#   seedvc   requirements-seedvc.txt  (torch 2.11.0 cu128, transformers 4.46.1)                         step 3
set -euo pipefail
source "$(dirname "$0")/_common.sh"

ROOT=$REPO/envs; P313=python3.13; P310=python3.10; TORCH_INDEX=https://download.pytorch.org/whl/cu128
while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help) usage 0 ;;
    --python313) P313=${2:?--python313 needs a path}; shift 2 ;;
    --python310) P310=${2:?--python310 needs a path}; shift 2 ;;
    --cpu-torch) TORCH_INDEX=https://download.pytorch.org/whl/cpu; shift ;;
    -*) echo "unknown option $1" >&2; usage 2 ;;
    *) ROOT=$1; shift ;;
  esac
done
command -v "$P313" > /dev/null || die "Python 3.13 '$P313' not found (pass --python313 PATH)"
command -v "$P310" > /dev/null || die "Python 3.10 '$P310' not found (pass --python310 PATH)"
ROOT=$(abspath "$ROOT"); mkdir -p "$ROOT"; ROOT=$(cd "$ROOT" && pwd)

make_env() {   # name python torch-pins torch-index requirements
  local d="$ROOT/$1"
  echo "== $1: $d ($("$2" --version 2>&1))"
  [ -x "$d/bin/python" ] || "$2" -m venv "$d"
  "$d/bin/python" -m pip install --upgrade pip
  # shellcheck disable=SC2086
  "$d/bin/python" -m pip install $3 --index-url "$4"
  "$d/bin/python" -m pip install -r "$5"
}

make_env main    "$P313" "torch==2.11.0 torchaudio==2.11.0 torchvision==0.26.0" "$TORCH_INDEX"    requirements.txt
make_env seedvc  "$P313" "torch==2.11.0 torchaudio==2.11.0" "$TORCH_INDEX"                        requirements-seedvc.txt
make_env denoise "$P310" "torch==2.0.1 torchaudio==2.0.2"   https://download.pytorch.org/whl/cpu  requirements-denoise.txt

cat <<EOF

Environments ready. Export these before running any script (e.g. in your shell profile):
  export P2_PYTHON=$ROOT/main/bin/python
  export P2_OMNI_PYTHON=$ROOT/main/bin/python
  export P2_SEEDVC_PYTHON=$ROOT/seedvc/bin/python
  export P2_DENOISE_PYTHON=$ROOT/denoise/bin/python
and the locations (see README.md, "Configuration"):
  export P2_MODELS_DIR=...  P2_LARGE_DIR=...  P2_WORK_DIR=...  P2_SEEDVC_CODE=...  P2_UTMOS_CODE=...
EOF
