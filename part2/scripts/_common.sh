#!/usr/bin/env bash
# Sourced by every scripts/*.sh: go to the repository root, pick the main Python, and small helpers.
#   P2_PYTHON     the Python of the main environment (requirements.txt)          (default: python)
#   P2_ENV_SETUP  optional file sourced first (environment activation, P2_* exports)
CALLER_PWD=$PWD                       # user paths given relative to the caller's folder are resolved here
export P2_CALLER_PWD=$CALLER_PWD      # ... also by Python tools that take paths (src.evaluation.part2_score)
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
# optional: a file that sets up the environment (activates the main environment, exports the P2_* variables)
if [ -n "${P2_ENV_SETUP:-}" ]; then set +u; source "$P2_ENV_SETUP"; set -u; fi
PY=${P2_PYTHON:-python}
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"

die() { echo "ERROR: $*" >&2; exit 1; }

# need_python CMD WHAT VAR: fail unless CMD runs as a Python interpreter
need_python() {
  command -v "$1" > /dev/null 2>&1 || die "$2 Python '$1' not found; set $3 (see scripts/setup_envs.sh)"
}

# config_path EXPR: print a path from include.config (the single source of every location)
config_path() { "$PY" -c "from include import config as C; print($1)"; }

# usage [CODE]: print the calling script's leading comment block (its help) and exit
usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit "${1:-0}"; }

# abspath PATH: PATH resolved against the folder the script was called from
abspath() { case "$1" in /*) printf '%s\n' "$1" ;; *) printf '%s\n' "$CALLER_PWD/$1" ;; esac; }
