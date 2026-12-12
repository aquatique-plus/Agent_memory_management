#!/bin/bash
# User-side paths for the 8-session α/λ runs. Sourced by every script in this folder;
# nothing here points at another user's files.
#
#   BIG_WORK   group scratch: checkpoints, gpt-oss-120b weights + vLLM image, caches  (~430 GB)
#   SMALL_WORK MemoryR2/memr2_runs: logs, results, QA dumps, final memory banks        (small)
#
# Set BIG_WORK once below (from `getquota` on the cluster), or pass it per job:
#   sbatch --export=ALL,BIG_WORK=/path/to/scratch/memr2_work ...

MEMR2_ROOT=${MEMR2_ROOT:?export MEMR2_ROOT=<work dir: memr2_runs/, hf_home/, checkpoints/, GPT_API_Key.txt>}
BIG_WORK=${BIG_WORK:?export BIG_WORK=<large scratch dir, ~430 GB>}

CODE_ROOT=${CODE_ROOT:?export CODE_ROOT=<repo checkout>}
REPO=$CODE_ROOT/src                         # this repo's src/
MINE_SCRIPTS=$CODE_ROOT/scripts/mine
SMALL_WORK=$MEMR2_ROOT/memr2_runs
HF_BIG=$BIG_WORK/hf_cache                   # gpt-oss-120b weights
KEY_FILE=$MEMR2_ROOT/GPT_API_Key.txt        # OpenAI key for embeddings; read inside the job, never printed
CONDA_ENV_NAME=memr2                        # used as is; nothing is installed into it
AA7B=$MEMR2_ROOT/checkpoints/answer_agent_aa_grpo_bf16   # our 7B GRPO answer agent (evaluation 2)
QWEN7B=$(ls -d "$MEMR2_ROOT"/hf_home/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/*/ 2>/dev/null | head -1 || true)
QWEN7B=${QWEN7B%/}                          # base policy, read-only from the existing HF cache
export MEMR2_ROOT BIG_WORK CODE_ROOT REPO MINE_SCRIPTS SMALL_WORK HF_BIG AA7B QWEN7B

memr2_check_paths() {
    if [[ "$BIG_WORK" == *SET_ME* ]]; then
        echo "[config] ERROR: set BIG_WORK in $MINE_SCRIPTS/config.sh (or --export=ALL,BIG_WORK=...)"; return 1
    fi
    mkdir -p "$BIG_WORK" "$HF_BIG" "$SMALL_WORK/logs" || { echo "[config] ERROR: cannot create $BIG_WORK"; return 1; }
    [ -w "$BIG_WORK" ] || { echo "[config] ERROR: $BIG_WORK not writable"; return 1; }
    [ -n "$QWEN7B" ] && [ -f "$QWEN7B/config.json" ] || { echo "[config] ERROR: Qwen2.5-7B-Instruct not in $MEMR2_ROOT/hf_home"; return 1; }
}

# Conda env + the 8-session verl. The env's editable verl points at the older code copy
# (Agent_memory_management-main/src); PYTHONPATH puts the 8-session copy first, for this job only
# (Ray workers inherit it). The env itself is not modified.
memr2_activate() {
    set +u
    module reset >/dev/null 2>&1
    module load miniconda/24.11.3
    eval "$(conda shell.bash hook)"
    conda activate "$CONDA_ENV_NAME"
    set -u
    export CONDA_ENV=$CONDA_PREFIX
    export PATH="$CONDA_PREFIX/bin:$PATH"
    export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
    export PYTHONPATH="$REPO/src/verl${PYTHONPATH:+:$PYTHONPATH}"
}

# Keys: OpenAI from KEY_FILE (same pattern as eval_ood/run_eval.sbatch). HF and W&B are optional:
# all models are public, and without WANDB_API_KEY the trainer logs to the console only.
memr2_load_keys() {
    OPENAI_API_KEY=$(grep -oE 'sk-[A-Za-z0-9_-]+' "$KEY_FILE" 2>/dev/null | head -1)
    export OPENAI_API_KEY
    [ -n "$OPENAI_API_KEY" ] || { echo "[config] ERROR: no sk-... key found in $KEY_FILE"; return 1; }
    export HF_TOKEN=${HF_TOKEN:-}
    if [ -n "${WANDB_API_KEY:-}" ]; then MEMR2_LOGGER='["console","wandb"]'; else MEMR2_LOGGER='["console"]'; fi
    export MEMR2_LOGGER
}

# vLLM usage reporting appends to ~/.config/vllm/usage_stats.json and logs harmless quota errors when a fileset is full.
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
