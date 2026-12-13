#!/bin/bash
# Selector Stage 2: co-train selector + memory manager (reasoning).
#   fact extractor (meta_thinking) : hf_fixed, frozen          -> trainer (rema env)
#   memory manager (reasoning)     : hf_fixed, trained         -> trainer (rema env)
#   answer agent                   : gpt-oss-120b, not trained -> vLLM server below (rema-gptoss env)
#   LLM judge                      : gpt-4o-mini (OpenAI API, JUDGE_*); training reward itself is F1
set -eo pipefail
cd /nfs/roberts/project/cpsc4880/cpsc4880_hw627/memory-r2-next
# ---------------- GPU layout (all overridable from the environment) ----------------
#   ANSWER_GPUS / ANSWER_TP / ANSWER_GPU_UTIL : gpt-oss answer server
#   TRAIN_GPUS                                : GPUs the trainer (Ray) may use
#   AGENT0_GPUS / AGENT0_TP                   : frozen fact extractor (vLLM only)
#   AGENT1_GPUS / AGENT1_TP                   : memory manager (FSDP + vLLM, trained)
# Defaults = original 4-GPU layout: gpt-oss TP2 on 0,1 shared with agent0; agent1 on 2,3.
TRAIN_GPUS="${TRAIN_GPUS:-0,1,2,3}"
LOG_DIR="$PWD/logs"
mkdir -p "$LOG_DIR"

# ---------------- answer agent: gpt-oss-120b vLLM server ----------------
ANSWER_MODEL_PATH="${ANSWER_MODEL_PATH:-/nfs/roberts/scratch/cpsc4880/cpsc4880_hw627/memory2/gpt-oss-120b}"
ANSWER_PORT="${ANSWER_PORT:-8100}"
# gpt-oss only on GPUs 0,1 (TP=2): GPUs 2,3 stay free for memory-manager training
# (with gpt-oss on all 4 GPUs the actor's log-prob forward OOMed on 2,3).
# vLLM 0.10 utilization = this server's own share: ~34 GB weights + ~10 GB
# activations + a few GB KV per GPU.
ANSWER_GPUS="${ANSWER_GPUS:-0,1}"
ANSWER_TP="${ANSWER_TP:-2}"
ANSWER_GPU_UTIL="${ANSWER_GPU_UTIL:-0.62}"
ANSWER_URL="http://127.0.0.1:${ANSWER_PORT}/v1"
GPTOSS_PY="/nfs/roberts/project/cpsc4880/cpsc4880_hw627/envs/rema-gptoss/bin/python"

# readiness probe without curl (crimson has no curl); bypasses any proxy
answer_ready() {
    "$GPTOSS_PY" -c "import sys, urllib.request as u; u.build_opener(u.ProxyHandler({})).open(sys.argv[1], timeout=5)" \
        "${ANSWER_URL}/models" >/dev/null 2>&1
}

if answer_ready; then
    echo "Answer server already running at ${ANSWER_URL}"
else
    echo "Starting gpt-oss-120b answer server on port ${ANSWER_PORT} (log: ${LOG_DIR}/answer_server_${SLURM_JOB_ID:-manual}.log)"
    CUDA_VISIBLE_DEVICES="$ANSWER_GPUS" "$GPTOSS_PY" -m vllm.entrypoints.openai.api_server \
        --model "$ANSWER_MODEL_PATH" \
        --served-model-name "${ANSWER_MODEL:-gpt-oss-120b}" \
        --tensor-parallel-size "$ANSWER_TP" \
        --gpu-memory-utilization "$ANSWER_GPU_UTIL" \
        --max-model-len 32768 \
        --host 127.0.0.1 --port "$ANSWER_PORT" \
        > "${LOG_DIR}/answer_server_${SLURM_JOB_ID:-manual}.log" 2>&1 &
    ANSWER_PID=$!
    trap 'echo "Stopping answer server (pid ${ANSWER_PID})"; kill ${ANSWER_PID} 2>/dev/null || true' EXIT
    for i in $(seq 1 180); do   # up to 30 min
        if answer_ready; then
            echo "Answer server ready after $((i * 10))s"
            break
        fi
        if ! kill -0 "$ANSWER_PID" 2>/dev/null; then
            echo "Answer server exited during startup; last log lines:" >&2
            tail -n 30 "${LOG_DIR}/answer_server_${SLURM_JOB_ID:-manual}.log" >&2
            exit 1
        fi
        sleep 10
    done
    if ! answer_ready; then
        echo "Answer server not ready after 30 min; see ${LOG_DIR}/answer_server_${SLURM_JOB_ID:-manual}.log" >&2
        exit 1
    fi
fi

export ANSWER_PROVIDER=openai
export ANSWER_BASE_URLS="$ANSWER_URL"
export ANSWER_MODEL="${ANSWER_MODEL:-gpt-oss-120b}"
# Speedup A: parallel QA requests per trajectory row (default in rema.py is 4, which
# kept gpt-oss at only 16 concurrent requests / 6% KV cache). 16 per row ->
# up to 128 concurrent for an 8-row batch. Answers use temperature 0, so scores
# are unchanged; only throughput changes.
export REMA_REWARD_MAX_INNER_WORKERS="${REMA_REWARD_MAX_INNER_WORKERS:-16}"
# Speedup B: in local replay, intermediate sessions only answer the QAs that
# feed per_session_f1[current session] (identical values; see rema.py).
export REMA_LOCAL_SESSION_QA_ONLY="${REMA_LOCAL_SESSION_QA_ONLY:-1}"
# Speedup C: replay the local branches of all selected conversations as one batch.
export REMA_BATCH_LOCAL_ROLLOUTS="${REMA_BATCH_LOCAL_ROLLOUTS:-1}"
echo "speedups: inner_workers=${REMA_REWARD_MAX_INNER_WORKERS} session_qa_only=${REMA_LOCAL_SESSION_QA_ONLY} batch_local=${REMA_BATCH_LOCAL_ROLLOUTS}"
export ANSWER_API_KEY=EMPTY

# ---------------- LLM judge: gpt-4o-mini ----------------
export JUDGE_PROVIDER=openai
export JUDGE_BASE_URLS="https://api.openai.com/v1"
if [[ -z "${JUDGE_API_KEY:-}" ]]; then
    if [[ -t 0 ]]; then
        read -rsp "OpenAI API key (for gpt-4o-mini judge): " JUDGE_API_KEY
        printf '\n'
        export JUDGE_API_KEY
    else
        echo "Set JUDGE_API_KEY in the environment before running non-interactively." >&2
        exit 1
    fi
fi
export OPENAI_API_KEY="${OPENAI_API_KEY:-$JUDGE_API_KEY}"
export OPENAI_JUDGE_MODEL="gpt-4o-mini"

# ---------------- trainer (Qwen models, standard env) ----------------
export PATH="/nfs/roberts/project/cpsc4880/cpsc4880_hw627/envs/rema/bin:$PATH"   # conda env (no bin/activate); puts its python first
export CUDA_VISIBLE_DEVICES="$TRAIN_GPUS"
LAYOUT_ARGS=()
[[ -n "${AGENT0_GPUS:-}" ]] && LAYOUT_ARGS+=("trainer.agent0_n_gpus=${AGENT0_GPUS}")
[[ -n "${AGENT1_GPUS:-}" ]] && LAYOUT_ARGS+=("trainer.agent1_n_gpus=${AGENT1_GPUS}")
[[ -n "${AGENT0_TP:-}"   ]] && LAYOUT_ARGS+=("trainer.agent0_tp=${AGENT0_TP}")
[[ -n "${AGENT1_TP:-}"   ]] && LAYOUT_ARGS+=("trainer.agent1_tp=${AGENT1_TP}")
echo "[settings] $(env | grep -E "^(REMA_(DATE_NORMALIZE|SHOW_UPDATE_DATES|DEDUP)|ANSWER_AGENT_MAX_[A-Z_]+|ANSWER_MODEL)=" | sort | tr "\n" " ")"
echo "GPU layout: answer=${ANSWER_GPUS} (TP ${ANSWER_TP}, util ${ANSWER_GPU_UTIL}), trainer=${TRAIN_GPUS}, ${LAYOUT_ARGS[*]:-agents use n_gpus_per_node}"
export PYTHONPATH="$PWD/src/src/verl:$PWD/src/src:$PWD/src:${PYTHONPATH:-}"
# keep a copy of the console output (pipefail keeps python's exit code).
# PYTHONUNBUFFERED: without it, piping into tee makes Python buffer output in
# blocks, so the terminal looks frozen for minutes.
export PYTHONUNBUFFERED=1
TRAIN_LOG="${LOG_DIR}/train_$(date +%Y%m%d_%H%M%S).log"
echo "Training log: ${TRAIN_LOG}"
python -m verl.rema_separated_trainer.main_ppo "${LAYOUT_ARGS[@]}" "$@" 2>&1 | tee "$TRAIN_LOG"
