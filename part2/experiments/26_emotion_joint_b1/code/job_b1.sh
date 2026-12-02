#!/bin/bash
# (as run; scheduler header removed; 1 GPU unless stated)
# Joint B1 emotion test jobs (emotion_b1/README in the docstrings):
#   STAGE=route : start the a team member's Gemma-4-31B router (B1/start_router.sh, vLLM, needs a whole 80 GB GPU) and tag every
#                 sentence (emotion_b1/route_tags.py) -> emotion_b1/work/tags.json
#   STAGE=gen   : SHARD=b1_<k>: Joint B1 synthesis (emotion_b1/b1_gen.py)
#   STAGE=assemble : DST=<listen root> (CPU is enough)
set -uo pipefail
P2C=${P2_WORK_DIR}
B1=${B1_FOLDER}
export B1_FOLDER=$B1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
joint_env() { set +u; source ${OMNI_ENV_SH}; set -u; cd $P2C; export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2; }
case "${STAGE:?}" in
  route)
    export B1_ROUTER_PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')
    export B1_ROUTER_HOST=127.0.0.1 B1_ROUTER_URL="http://127.0.0.1:$B1_ROUTER_PORT/v1"
    log=$P2C/logs/emotion_b1/router_server.log
    bash $B1/start_router.sh > $log 2>&1 &
    router=$!
    trap 'kill $router 2>/dev/null; wait $router 2>/dev/null' EXIT
    for i in $(seq 1 300); do
      kill -0 $router 2>/dev/null || { echo "FAIL: router died"; tail -30 $log; exit 1; }
      curl -fsS --max-time 2 "$B1_ROUTER_URL/models" >/dev/null 2>&1 && break
      sleep 3
    done
    curl -fsS --max-time 2 "$B1_ROUTER_URL/models" >/dev/null || { echo "FAIL: router not ready"; tail -30 $log; exit 1; }
    echo "router ready"
    joint_env; python -u emotion_b1/route_tags.py ;;
  gen) joint_env; python -u emotion_b1/b1_gen.py ;;
  assemble) joint_env; python -u emotion_b1/assemble_b1.py "${DST:?}" ;;
esac
