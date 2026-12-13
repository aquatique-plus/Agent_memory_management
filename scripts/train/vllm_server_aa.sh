#!/bin/bash
# Trained answer agent for TEST_ONLY eval. Started by train_memory_run.sh on the answer-agent node when
# AA_MODEL_PATH is set: one vLLM server per visible GPU (TP=1) on ports VLLM_BASE_PORT, +1, ...
# Uses the memory_r2 conda env's vLLM (fine for Qwen2.5-style models). Blocks until the servers exit.
AA_MODEL_PATH=${AA_MODEL_PATH:?Set AA_MODEL_PATH}
AA_CONDA_ENV=${AA_CONDA_ENV:?Set AA_CONDA_ENV}
AA_DTYPE=${AA_DTYPE:-bfloat16}
# judge_llm.py caps prompts at ANSWER_AGENT_MAX_PROMPT_TOKENS (12288) and answers at ANSWER_AGENT_MAX_TOKENS (1024).
AA_MAX_MODEL_LEN=${AA_MAX_MODEL_LEN:-13312}
VLLM_BASE_PORT=${VLLM_BASE_PORT:?Set VLLM_BASE_PORT}
SERVER_LOG_DIR=${SERVER_LOG_DIR:?Set SERVER_LOG_DIR}

export PATH="$AA_CONDA_ENV/bin:$PATH"
unset ROCR_VISIBLE_DEVICES
LOCAL=/tmp/$USER/aa_${SLURM_JOB_ID:-local}
export VLLM_CACHE_ROOT=$LOCAL/vllm_cache TORCHINDUCTOR_CACHE_DIR=$LOCAL/inductor_cache XDG_CACHE_HOME=$LOCAL/xdg_cache
mkdir -p "$LOCAL" "$SERVER_LOG_DIR"
trap 'kill $(jobs -p) 2>/dev/null; rm -rf "$LOCAL"' EXIT

IFS=',' read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES:?CUDA_VISIBLE_DEVICES not set}"
echo "[aa] node=$(hostname) GPUs=${CUDA_VISIBLE_DEVICES} -> ${#GPUS[@]} server(s), model=$AA_MODEL_PATH dtype=$AA_DTYPE"
for i in "${!GPUS[@]}"; do
    PORT=$((VLLM_BASE_PORT + i))
    echo "[aa $i] GPU=${GPUS[$i]} port=$PORT"
    CUDA_VISIBLE_DEVICES=${GPUS[$i]} python -m vllm.entrypoints.openai.api_server \
        --model "$AA_MODEL_PATH" \
        --served-model-name "$AA_MODEL_PATH" \
        --host 0.0.0.0 --port "$PORT" \
        --tensor-parallel-size 1 \
        --max-model-len "$AA_MAX_MODEL_LEN" \
        --dtype "$AA_DTYPE" \
        --gpu-memory-utilization 0.85 \
        --max-num-seqs 512 \
        > "$SERVER_LOG_DIR/aa_server_$i.log" 2>&1 &
done
wait
