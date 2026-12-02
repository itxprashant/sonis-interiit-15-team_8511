# Blocks shared by the GPU-cluster job scripts. Source after cluster.env (see cluster.env.example, docs/cluster/cluster.md):
#   CLUSTER_ROOT=${JOB_WORKDIR:?submit from the repo root}
#   source "$CLUSTER_ROOT/cluster.env" && source "$CLUSTER_ROOT/shared/jobs/common.sh" || { echo "!!!! cluster.env or common.sh missing"; exit 1; }
# Functions only; sourcing changes nothing.
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"

# batch hands out GPU UUIDs in CUDA_VISIBLE_DEVICES; vLLM wants indices. No-op when the variable holds no UUID.
cuda_uuid_to_index() {
  local ids U u i
  if [[ "${CUDA_VISIBLE_DEVICES:-}" == *GPU-* ]]; then
    ids=(); IFS=',' read -ra U <<< "$CUDA_VISIBLE_DEVICES"
    for u in "${U[@]}"; do i=$(nvidia-smi --query-gpu=uuid --format=csv,noheader | grep -n -i "${u// /}" | cut -d: -f1); ids+=($((i - 1))); done
    export CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${ids[*]}")
  fi
}

# Cache dirs under $W/cache (sets C, creates $C/tmp). Arguments name what to export; none = vllm inductor triton xdg tmp.
#   vllm VLLM_CACHE_ROOT  inductor TORCHINDUCTOR_CACHE_DIR  triton TRITON_CACHE_DIR  xdg XDG_CACHE_HOME  tmp TMPDIR  hf HF_HOME  mpl MPLCONFIGDIR
cache_env() {
  : "${W:?W (the sandbox dir) is not set: cluster.env}"
  local n; [ $# -gt 0 ] || set -- vllm inductor triton xdg tmp
  C=$W/cache; mkdir -p "$C/tmp"
  for n in "$@"; do
    case $n in
      vllm) export VLLM_CACHE_ROOT=$C/vllm ;;
      inductor) export TORCHINDUCTOR_CACHE_DIR=$C/inductor ;;
      triton) export TRITON_CACHE_DIR=$C/triton ;;
      xdg) export XDG_CACHE_HOME=$C/xdg ;;
      tmp) export TMPDIR=$C/tmp ;;
      hf) export HF_HOME=$C/hf ;;
      mpl) export MPLCONFIGDIR=$C/mpl ;;
      *) echo "cache_env: unknown $n" >&2; return 2 ;;
    esac
  done
}

# Wait for a local vLLM server: vllm_wait PORT TRIES [PID]. Polls /v1/models every 10 s, up to TRIES times; with PID it also
# stops early once that process is gone. Returns 0 when the server answers, 1 otherwise; the caller prints its own failure.
vllm_wait() {
  local port=$1 tries=$2 pid=${3:-} i
  for i in $(seq 1 "$tries"); do
    curl -sf http://127.0.0.1:$port/v1/models >/dev/null && break
    if [ -n "$pid" ]; then kill -0 "$pid" 2>/dev/null || break; fi
    sleep 10
  done
  curl -sf http://127.0.0.1:$port/v1/models >/dev/null
}
