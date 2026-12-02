# Sourced by every stage script (from the repository root): site setup, offline mode, thread caps, work and log folders.
#   P1_ENV_SETUP  optional file sourced first, for site-specific setup (module loads, conda/venv activation, P1_* paths)
#   P1_WORK_DIR   stage outputs (default work/);  P1_LOG_DIR  logs (default <P1_WORK_DIR>/logs)
set -uo pipefail
if [ -n "${P1_ENV_SETUP:-}" ]; then
  set +u; source "$P1_ENV_SETUP" || { echo "FAIL: cannot source $P1_ENV_SETUP"; exit 1; }; set -u
fi
export P1_WORK_DIR=${P1_WORK_DIR:-$(pwd)/work}
export P1_LOG_DIR=${P1_LOG_DIR:-$P1_WORK_DIR/logs}
export P1_MODELS_DIR=${P1_MODELS_DIR:-$(pwd)/models}
mkdir -p "$P1_WORK_DIR" "$P1_LOG_DIR"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} MKL_NUM_THREADS=${MKL_NUM_THREADS:-2}
python -c "import sys; sys.exit(0 if sys.version_info[:2] == (3, 13) else 1)" 2>/dev/null || { echo "FAIL: the pipeline requires Python 3.13 (found $(python -c 'import platform; print(platform.python_version())' 2>/dev/null))"; exit 1; }
python -c "import include.config, src" 2>/dev/null || { echo "FAIL: run from the repository root with the pipeline environment active"; exit 1; }
# need VAR...: stop with exit code 2 unless every named variable is set (e.g. need PLANG J NJ)
need() { local v; for v in "$@"; do [ -n "${!v:-}" ] || { echo "FAIL: $v is not set (usage: see the header of $0)" >&2; exit 2; }; done; }
# known_language NAME: stop with exit code 2 unless NAME is a key of include/config.py LANGUAGES
known_language() {
  python -c "import sys; from include import config as C; sys.exit(0 if sys.argv[1] in C.LANGUAGES else 1)" "$1" || {
    echo "FAIL: unknown language '$1'; expected one of: $(python -c 'from include import config as C; print(*sorted(C.LANGUAGES))')" >&2
    exit 2; }
}
# visible_gpus: export CUDA_VISIBLE_DEVICES, the GPU list that src/run_language.sh and every GPU stage use. A
# scheduler's (or the user's) setting is kept; when it is unset (a machine without a scheduler) it becomes every GPU that
# nvidia-smi lists, so all stages see the same devices. Stops when no GPU is visible.
visible_gpus() {
  if [ -z "${CUDA_VISIBLE_DEVICES+x}" ]; then
    local n; n=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ' || true)
    if [ "${n:-0}" -ge 1 ]; then export CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((n - 1))); fi
  fi
  [ -n "$(echo "${CUDA_VISIBLE_DEVICES:-}" | tr -d ', ')" ] || {
    echo "FAIL: no GPU visible (CUDA_VISIBLE_DEVICES is empty, or unset and nvidia-smi lists no GPU)" >&2; exit 1; }
}
echo "python $(command -v python)  $(date)"
