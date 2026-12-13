#!/bin/bash
# Stop the background gpt-oss-120b answer server started by start_answer_server.sh.
cd /nfs/roberts/project/cpsc4880/cpsc4880_hw627/memory-r2-next
PID_FILE="logs/answer_server.pid"
ANSWER_PORT="${ANSWER_PORT:-8100}"

if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    PID=$(cat "$PID_FILE")
    echo "Stopping answer server (pid ${PID})"
    # setsid made it a process-group leader: stop the API server and its TP workers together
    kill -TERM -- "-${PID}" 2>/dev/null || kill -TERM "$PID"
else
    echo "No live pid file; stopping any of your vLLM servers on port ${ANSWER_PORT}"
    pkill -TERM -u "$USER" -f "vllm.entrypoints.openai.api_server.*--port ${ANSWER_PORT}" || true
fi

for i in $(seq 1 30); do
    if ! pgrep -u "$USER" -f "vllm.entrypoints.openai.api_server.*--port ${ANSWER_PORT}" >/dev/null; then
        rm -f "$PID_FILE"
        echo "Stopped. Check GPU memory with: nvidia-smi"
        exit 0
    fi
    sleep 2
done
echo "Still running after 60s; force killing" >&2
pkill -KILL -u "$USER" -f "vllm.entrypoints.openai.api_server.*--port ${ANSWER_PORT}" || true
rm -f "$PID_FILE"
