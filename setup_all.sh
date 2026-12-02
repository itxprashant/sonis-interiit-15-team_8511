#!/usr/bin/env bash
# One command that sets up the whole repository on a Linux machine: every part's Python environments, the pinned public
# models (Hugging Face and pinned code), our own large files from S3 (SHA-256 verified), and a final verification.
# It only calls each part's own setup commands (README "Setup and weights"), in order; every step is idempotent, so a
# re-run reuses what is already there and fetches only what is missing.
#
#   bash setup_all.sh                       # all four parts
#   bash setup_all.sh --parts 2,4           # some parts (comma list of 1 2 3 4)
#   bash setup_all.sh --check               # verify only: download and install nothing
#
# Options:
#   --parts LIST          parts to set up (default 1,2,3,4)
#   --cpu                 CPU torch builds for Parts 1 and 2 (tests and CPU stages only; GPU stages need the CUDA default)
#   --inference-only      Part 2: only the models inference needs (no evaluation or training models)
#   --with-vaani          Part 1: also the pinned Vaani Bhojpuri audio pool (needed only to re-run the Part 1 pipeline)
#   --with-part1-vllm     Part 1: also the vLLM environment (needed only to re-label romanization with Gemma)
#   --no-part3-baseline   Part 3: skip the vLLM environment and the Sarvam-M weights of the Appendix C baseline (about
#                         48 GB); the frozen Part 3 command needs them for the baseline outputs
#   --keep-going          continue with the next step after a failure (the summary lists every failed step)
#   --check               verification only (the last stage below)
#
# Interpreters (override with these variables): PY313 (Parts 1, 2, 3; default python3.13), PY310 (Part 2 DeepFilterNet,
# Part 3 vLLM; python3.10), PY314 (Part 4 core; python3.14), PY311 (Part 4 pronunciation; python3.11).
# Gated models (indic-transcribe-core/-flex, SraVaani, Vaani, IndicConformer, Gemma): accept their terms on Hugging Face
# with your account and run `hf auth login` (or export HF_TOKEN) before this script.
# Space: our large files are about 4.8 GB (Part 1), 9.2 GB (Part 2) and 2-4 GB (Part 3); the public models add tens of
# GB, the Part 3 baseline LLM about 48 GB, the Vaani pool far more. Logs: scratch/setup/<step>.log.
# At the end it writes env_setup.sh (git-ignored, absolute paths of this machine): `source env_setup.sh` exports the
# variables the parts' commands read (P1_ENV_SETUP, P2_PYTHON, P2_*_DIR, ...).
set -uo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
cd "$ROOT"

PARTS=1,2,3,4; CPU=0; INFER=0; VAANI=0; P1VLLM=0; P3BASE=1; KEEP=0; CHECK=0
while [ $# -gt 0 ]; do
  case "$1" in
    --parts) PARTS=${2:?--parts needs a list like 1,2,3,4}; shift 2 ;;
    --cpu) CPU=1; shift ;;
    --inference-only) INFER=1; shift ;;
    --with-vaani) VAANI=1; shift ;;
    --with-part1-vllm) P1VLLM=1; shift ;;
    --no-part3-baseline) P3BASE=0; shift ;;
    --keep-going) KEEP=1; shift ;;
    --check) CHECK=1; shift ;;
    -h|--help) sed -n '2,32p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option $1 (bash setup_all.sh --help)" >&2; exit 2 ;;
  esac
done
want() { case ",$PARTS," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }
for p in ${PARTS//,/ }; do case "$p" in 1|2|3|4) ;; *) echo "--parts: unknown part '$p'" >&2; exit 2 ;; esac; done

PY313=${PY313:-python3.13}; PY310=${PY310:-python3.10}; PY314=${PY314:-python3.14}; PY311=${PY311:-python3.11}
LOGS=$ROOT/scratch/setup; mkdir -p "$LOGS"
FAILED=(); DONE=()

step() {   # step NAME COMMAND...: run one step, its output to the screen and scratch/setup/NAME.log
  local name=$1; shift
  echo; echo "=== [$name] $*"
  local t0=$SECONDS
  ( "$@" ) 2>&1 | tee "$LOGS/$name.log"
  local rc=${PIPESTATUS[0]}
  if [ "$rc" = 0 ]; then
    DONE+=("$name ($((SECONDS - t0)) s)")
  else
    FAILED+=("$name (exit $rc; log scratch/setup/$name.log)")
    echo "!!! [$name] failed with exit $rc"
    [ "$KEEP" = 1 ] || { summary; exit 1; }
  fi
}

summary() {
  echo; echo "=================== setup_all.sh summary (parts $PARTS$([ "$CHECK" = 1 ] && echo ', --check'))"
  for d in "${DONE[@]}"; do echo "  ok      $d"; done
  for f in "${FAILED[@]}"; do echo "  FAILED  $f"; done
  [ ${#FAILED[@]} = 0 ] && echo "all steps passed" || echo "${#FAILED[@]} step(s) failed"
}

need_py() {   # need_py CMD VERSION WHAT: the interpreter exists and is that version
  "$1" -c "import sys; sys.exit(0 if '%d.%d' % sys.version_info[:2] == '$2' else 1)" 2>/dev/null \
    || { echo "!!! $3 needs Python $2: '$1' is missing or another version (set the variable named in --help)"; return 1; }
}

preflight() {
  local bad=0
  want 1 && { need_py "$PY313" 3.13 "Part 1" || bad=1; }
  want 2 && { need_py "$PY313" 3.13 "Part 2 (main, Seed-VC)" || bad=1; need_py "$PY310" 3.10 "Part 2 (DeepFilterNet)" || bad=1; }
  want 3 && { need_py "$PY313" 3.13 "Part 3" || bad=1; [ "$P3BASE" = 0 ] || need_py "$PY310" 3.10 "Part 3 (vLLM baseline server)" || bad=1; }
  want 4 && { need_py "$PY314" 3.14 "Part 4 (core)" || bad=1; need_py "$PY311" 3.11 "Part 4 (pronunciation)" || bad=1; }
  command -v git >/dev/null || echo "note: git not found (Part 2 pins the Seed-VC and UTMOSv2 code by commit with git)"
  if [ -n "${HF_TOKEN:-}" ] || [ -s "${HF_HOME:-$HOME/.cache/huggingface}/token" ]; then
    echo "Hugging Face token found (gated models can be fetched once their terms are accepted)"
  else
    echo "!!! no Hugging Face token: run 'hf auth login' (or export HF_TOKEN) first; the gated models will fail without it"
  fi
  echo "free space here: $(df -h "$ROOT" | awk 'NR==2 {print $4}')"
  return $bad
}

# ------------------------------------------------------------------------------------------------ setup per part
part1_setup() {
  local flags=(--models); [ "$P1VLLM" = 1 ] && flags+=(--vllm)
  step p1-env-models env PY="$PY313" TORCH_INDEX="${TORCH_INDEX_P1:-$([ "$CPU" = 1 ] && echo https://download.pytorch.org/whl/cpu || echo https://download.pytorch.org/whl/cu128)}" \
    bash part1/scripts/setup_env.sh "${flags[@]}"
  [ "$VAANI" = 1 ] && step p1-vaani bash -c "cd part1 && .venv/bin/python tools/download.py vaani Bhojpuri"
  step p1-large-files python3 fetch_large_files.py --only part1/
}

part2_setup() {
  local envflags=(--python313 "$PY313" --python310 "$PY310"); [ "$CPU" = 1 ] && envflags+=(--cpu-torch)
  local dlflags=(); [ "$INFER" = 1 ] && dlflags+=(--inference-only)
  step p2-envs bash part2/scripts/setup_envs.sh "${envflags[@]}"
  step p2-models env P2_PYTHON="$ROOT/part2/envs/main/bin/python" P2_DENOISE_PYTHON="$ROOT/part2/envs/denoise/bin/python" \
    bash part2/scripts/download.sh "${dlflags[@]}"
  step p2-large-files bash -c "cd part2 && python3 fetch_large_files.py"
}

P3_LARGE="--only part3/weights/tagger_lora_large/ --only part3/weights/sense_lora_large_2/ --only part3/weights/muril-large-cased/ --only part3/weights/spell_freq/"
part3_setup() {
  step p3-env bash -c "cd part3 && { [ -x .venv/bin/python ] || '$PY313' -m venv .venv; } \
    && .venv/bin/python -m pip install -q -r requirements/part3-eval.txt && .venv/bin/python -m pip install -q -e '.[dev]'"
  [ "$P3BASE" = 1 ] && step p3-vllm-env bash -c "cd part3 && { [ -x .venv-vllm/bin/python ] || '$PY310' -m venv .venv-vllm; } \
    && .venv-vllm/bin/python -m pip install -q -r requirements/part3-vllm.txt"
  # the shipped Part 3 models only (the tagger LoRA, the reader LoRAs, the spelling ranker's adapter and their MuRIL-large);
  # the older taggers C8L / C3 and readers listed in large_files.tsv are research records:
  # python3 fetch_large_files.py --only part3/ fetches them all
  step p3-large-files python3 fetch_large_files.py $P3_LARGE
  step p3-site-file part3_site_file
  if [ -f part3/eval/release/download_models.py ]; then   # MuRIL, IndicXlit, Gemma E4B (+ Sarvam-M), hashes checked
    local f=(); [ "$P3BASE" = 1 ] && f+=(--with-baseline)
    step p3-models bash -c "cd part3 && .venv/bin/python -m eval.release.download_models --dest '$ROOT/part3/models' \
      ${f[*]} --env-out '$ROOT/part3/cluster.env'"
  else
    echo "!!! part3/eval/release/download_models.py is not in this tree: fetch Part 3's public models by hand, at the revisions"
    echo "    in part3/eval/release/weights.md, and set their folders in part3/cluster.env (MURIL_DIR, XLIT_MODEL_DIR, M, ...)"
    FAILED+=("p3-models (no download module; see part3/eval/release/weights.md)")
  fi
}

part3_site_file() {   # part3/cluster.env for this machine (git-ignored), only if there is none yet
  if [ -f part3/cluster.env ]; then echo "part3/cluster.env exists: kept"; return 0; fi
  {
    echo "# written by setup_all.sh on $(date +%F) for this machine (git-ignored); see cluster.env.example for every variable"
    echo "W=\${W:-$ROOT/scratch/part3}"
    echo "M=\${M:-$ROOT/part3/models}"
    echo "TORCH_PY=\${TORCH_PY:-$ROOT/part3/.venv/bin/python}"
    echo "VLLM_ENV=\${VLLM_ENV:-$ROOT/part3/.venv-vllm}"
    echo "P2_REPO=\${P2_REPO:-$ROOT/part2}"
    echo "P2_PYTHON=\${P2_PYTHON:-$ROOT/part2/envs/main/bin/python}; P2_DENOISE_PYTHON=\${P2_DENOISE_PYTHON:-$ROOT/part2/envs/denoise/bin/python}"
    echo "P2_SEEDVC_PYTHON=\${P2_SEEDVC_PYTHON:-$ROOT/part2/envs/seedvc/bin/python}"
    echo "P2_MODELS_DIR=\${P2_MODELS_DIR:-$ROOT/part2/models}; P2_LARGE_DIR=\${P2_LARGE_DIR:-$ROOT/part2/large}"
    echo "P2_SEEDVC_CODE=\${P2_SEEDVC_CODE:-$ROOT/part2/third_party/seed-vc}; P2_WORK_DIR=\${P2_WORK_DIR:-$ROOT/scratch/part2_work}"
  } > part3/cluster.env
  mkdir -p "$ROOT/scratch/part3"
  echo "wrote part3/cluster.env"
}

part4_setup() {
  step p4-envs-models env PY_CORE="$PY314" PY_PRON="$PY311" bash -c "cd part4 && bash jobs/setup_envs.sh --prefetch"
}

write_env_file() {
  {
    echo "# written by setup_all.sh on $(date +%F): source it before running the parts' commands (absolute paths of this machine)"
    want 1 && echo "export P1_ENV_SETUP=$ROOT/part1/env_local.sh"
    if want 2; then
      echo "export P2_PYTHON=$ROOT/part2/envs/main/bin/python P2_OMNI_PYTHON=$ROOT/part2/envs/main/bin/python"
      echo "export P2_SEEDVC_PYTHON=$ROOT/part2/envs/seedvc/bin/python P2_DENOISE_PYTHON=$ROOT/part2/envs/denoise/bin/python"
      echo "export P2_MODELS_DIR=$ROOT/part2/models P2_LARGE_DIR=$ROOT/part2/large"
      echo "export P2_SEEDVC_CODE=$ROOT/part2/third_party/seed-vc P2_UTMOS_CODE=$ROOT/part2/third_party/UTMOSv2"
    fi
    want 3 && echo "# Part 3: its job scripts read part3/cluster.env"
    want 4 && echo "# Part 4: its commands use part4/.venv and part4/pronunciation/.venv directly"
  } > env_setup.sh
  echo "wrote env_setup.sh"
}

# ------------------------------------------------------------------------------------------------ verification
verify() {
  if want 1; then
    step check-p1-large python3 fetch_large_files.py --check --only part1/
    step check-p1-tests bash -c "cd part1 && .venv/bin/python -m tests.test_core"
  fi
  if want 2; then
    step check-p2-large bash -c "cd part2 && python3 fetch_large_files.py --check"
    step check-p2-tests env P2_PYTHON="$ROOT/part2/envs/main/bin/python" bash part2/scripts/run_tests.sh
  fi
  if want 3; then
    step check-p3-large python3 fetch_large_files.py --check $P3_LARGE
    [ -f part3/eval/release/download_models.py ] && step check-p3-models \
      bash -c "cd part3 && .venv/bin/python -m eval.release.download_models --dest '$ROOT/part3/models' --check"
    step check-p3-tests bash -c "cd part3 && .venv/bin/python -m pytest -q -p no:cacheprovider eval/tests/test_generate.py"
  fi
  if want 4; then
    step check-p4-core bash -c "cd part4 && .venv/bin/python tools/prefetch_models.py --group core --check"
    step check-p4-pron bash -c "cd part4 && pronunciation/.venv/bin/python tools/prefetch_models.py --group pron --check"
    step check-p4-freeze bash -c "cd part4 && pronunciation/.venv/bin/python -m pronunciation.freeze --check"
    step check-p4-tests bash -c "cd part4 && .venv/bin/python -m pytest -q -p no:cacheprovider scoring/tests"
  fi
}

# ------------------------------------------------------------------------------------------------ main
echo "setup_all.sh: parts $PARTS in $ROOT"
preflight || { echo "fix the interpreters above first"; exit 2; }
if [ "$CHECK" = 0 ]; then
  want 1 && part1_setup
  want 2 && part2_setup
  want 3 && part3_setup
  want 4 && part4_setup
  write_env_file
fi
verify
summary
[ ${#FAILED[@]} = 0 ]
