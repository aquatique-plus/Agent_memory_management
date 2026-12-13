#!/bin/bash
# Start the gpt-oss-120b answer server in the background and leave it running.
# bash.sh detects it on the same port and reuses it instead of reloading.
#   start:  bash start_answer_server.sh        (gpt-oss on GPUs 0,1, TP=2, util 0.62 by default)
#   stop:   bash stop_answer_server.sh
set -eo pipefail
cd /nfs/roberts/project/cpsc4880/cpsc4880_hw627/memory-r2-next
LOG_DIR="$PWD/logs"
mkdir -p "$LOG_DIR"
PID_FILE="${LOG_DIR}/answer_server.pid"

ANSWER_MODEL_PATH=/nfs/roberts/scratch/cpsc4880/cpsc4880_hw627/memory2/gpt-oss-120b
ANSWER_PORT="${ANSWER_PORT:-8100}"
# GPUs 0,1 only (TP=2); GPUs 2,3 are reserved for memory-manager training.
# vLLM 0.10 utilization = this server's own share (~34 GB weights + ~10 GB activations + KV).
ANSWER_TP="${ANSWER_TP:-2}"
ANSWER_GPU_UTIL="${ANSWER_GPU_UTIL:-0.62}"
ANSWER_GPUS="${ANSWER_GPUS:-0,1}"
ANSWER_URL="http://127.0.0.1:${ANSWER_PORT}/v1"
GPTOSS_PY="/nfs/roberts/project/cpsc4880/cpsc4880_hw627/envs/rema-gptoss/bin/python"

answer_ready() {
    "$GPTOSS_PY" -c "import sys, urllib.request as u; u.build_opener(u.ProxyHandler({})).open(sys.argv[1], timeout=5)" \
        "${ANSWER_URL}/models" >/dev/null 2>&1
}

if answer_ready; then
    echo "Answer server already running at ${ANSWER_URL} (nothing to do)"
    exit 0
fi

echo "Starting gpt-oss-120b on GPUs ${ANSWER_GPUS} (TP=${ANSWER_TP}, util=${ANSWER_GPU_UTIL}), port ${ANSWER_PORT}"
echo "Log: ${LOG_DIR}/answer_server.log"
# setsid + nohup: survives closing this terminal and Ctrl+C in other scripts
CUDA_VISIBLE_DEVICES="$ANSWER_GPUS" setsid nohup "$GPTOSS_PY" -m vllm.entrypoints.openai.api_server \
    --model "$ANSWER_MODEL_PATH" \
    --served-model-name gpt-oss-120b \
    --tensor-parallel-size "$ANSWER_TP" \
    --gpu-memory-utilization "$ANSWER_GPU_UTIL" \
    --max-model-len 32768 \
    --host 127.0.0.1 --port "$ANSWER_PORT" \
    > "${LOG_DIR}/answer_server.log" 2>&1 < /dev/null &
PID=$!
echo "$PID" > "$PID_FILE"
echo "pid ${PID} (saved to ${PID_FILE}); waiting for it to become ready (~3-4 min)..."

for i in $(seq 1 180); do   # up to 30 min
    if answer_ready; then
        echo "Answer server ready after $((i * 10))s. Now run: bash bash.sh"
        exit 0
    fi
    if ! kill -0 "$PID" 2>/dev/null; then
        echo "Answer server exited during startup; last log lines:" >&2
        tail -n 30 "${LOG_DIR}/answer_server.log" >&2
        rm -f "$PID_FILE"
        exit 1
    fi
    sleep 10
done
echo "Not ready after 30 min (server still running, pid ${PID}); check ${LOG_DIR}/answer_server.log" >&2
exit 1
