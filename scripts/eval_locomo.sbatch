#!/bin/bash
#SBATCH --job-name=memr2_eval
#SBATCH --partition=gpu_h200
#SBATCH --qos=normal
#SBATCH --gres=gpu:h200:3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18   # gpu_h200 caps at 6 CPUs per GPU
#SBATCH --mem=400G
#SBATCH --time=03:00:00
#SBATCH --output=/nfs/roberts/scratch/pi_qc88/wf287/memory_r2/logs/slurm_%x_%j.out
#
# LoCoMo test eval (paper setup), all in one 3xH200 job:
#   GPU 0     -> answer agent  (ahmedehabb/Memory-R2-answer-agent, vLLM server)
#   GPU 1, 2  -> memory manager (ahmedehabb/Memory-R2, verl test_only run)
# Settings follow upstream Memory-R2 (memory manager: scripts/vllm_clients/vllm_client_test_eval.sh with
# verl rollout defaults: bf16, gpu_memory_utilization 0.5, max_response_length 4096, no FSDP offload;
# answer agent: scripts/vllm_servers/vllm_server_qwen_n11_sft_cont_step50_BV_paper_qadump.sh: vLLM auto dtype,
# gpu_memory_utilization 0.40, no max_tokens / prompt truncation). Only difference: upstream gives the
# memory manager 4 GPUs, here it gets 2.
# Then scores the QA dump with F1/BLEU only (no LLM judge).
#
# Submit:
#   sbatch scripts/eval_locomo.sbatch
# Overrides (env, e.g. `sbatch --export=ALL,RUN_TAG=foo scripts/eval_locomo.sbatch`):
#   MODEL_PATH_OVERRIDE  memory manager (default ahmedehabb/Memory-R2)
#   ANSWER_AGENT_MODEL   answer agent   (default ahmedehabb/Memory-R2-answer-agent)
#   ANSWER_AGENT_DTYPE   answer-agent vLLM dtype (default auto, as upstream)
#   MODEL_DTYPE          memory-manager vLLM rollout dtype (default: verl's bfloat16, as upstream)
#   MAX_OUTPUT_TOKENS    cap generated tokens per call for both models (default: upstream, i.e. memory
#                        manager 4096 and no answer-agent cap)
#   ANSWER_AGENT_HF_OFFLINE=1  serve the answer agent from the local HF cache only (pre-download it first)
#   RUN_TAG              label for logs / dump dir (default memr2_paper)
#   LLM_JUDGE=1          also score the dump with the LLM judge (LLM_JUDGE_* in src/.env)
#   REMA_DUMP_MEMOPS     log every memory-bank op to qa_dumps/<run>/memory_ops/ (default 1; 0 disables)
#   LLM_JUDGE_PROVIDER   azure (own key, default) | openai (reuse embedding OPENAI_API_KEY)
#   ROLLOUT_GPU_MEM_UTIL vLLM rollout gpu_memory_utilization (default 0.5, upstream)
#   MM_PARAM_OFFLOAD=1   keep the FSDP actor/ref on CPU (frees ~25GB/GPU for KV cache if 0.5 OOMs)
#   EXTRA_HYDRA_OVERRIDES  extra hydra overrides, applied after the memory defaults below
#   2x H100 layout: sbatch --partition=gpu_h100 --gres=gpu:h100:2 with MM_PARAM_OFFLOAD=1 and, for gpt-oss
#   on one 80GB GPU, VLLM_GPU_MEM_UTIL=0.92 VLLM_MAX_NUM_SEQS=128 (as train_memory_h200x2_h100x1.sbatch)
#   CKPT_TRAIN_JOB       training job id; sets CKPT_EXP_DIR to $SCRATCH/checkpoints/curr_*_<id>_*
#   CKPT_EXP_DIR         training run dir (checkpoints/<exp>); evaluates global_step_<best>/hf_fixed from its
#                        best_checkpoint_info.txt (overrides MODEL_PATH_OVERRIDE)
#   CKPT_STEP            evaluate global_step_<CKPT_STEP>/hf_fixed instead of the best-on-val step
#   SEGMENTS_FILE        surprisal segments.json: test data gets segment_bounds_json (pair with
#                        +actor_rollout_ref.rollout.use_segment_bounds=True and MAX_NUM_TURNS >= max segments)
#   SEGMENTS_FILE=dyn    fact-token dynamic segments of the evaluated step: $CKPT_EXP_DIR/dyn_segments/step_<step>.json
#                        (written by rema_trainer/dyn_segments.py during training)
#   MAX_NUM_TURNS        rollout turns per session (client default 6)
#   EVAL_DATA_SEED       data_preprocess.py seed for the regenerated eval data (test split is fixed by TEST_IDS)
#   MEMORY_ONLY=1        memory banks only: all GPUs (1 is fine) run the memory manager, no answer agent,
#                        empty QA predictions (REMA_SKIP_QA); answer from the banks afterwards
#   EVAL_TEST_JSON       LoCoMo-format json whose conversations all form the test split (LongMemEval, 2026-12-03);
#                        pair with TEST_BATCH_CONVS (conversations per test batch, vllm_client_test_eval.sh)

set -uo pipefail

SCRIPTS=/nfs/roberts/project/pi_qc88/wf287/memory_r2/scripts
REPO=/nfs/roberts/project/pi_qc88/wf287/memory_r2/src
SCRATCH=/nfs/roberts/scratch/pi_qc88/wf287/memory_r2
SHARED_CONDA_ENV=/nfs/roberts/project/pi_qc88/wf287/conda-envs/memory_r2
ENV_PACK=$SCRATCH/envpack/memory_r2.tar.zst   # tar of $SHARED_CONDA_ENV; rebuild after changing the env
mkdir -p "$SCRATCH/logs"

# ---------------------------------------------------------------------------
# Split the 3 allocated GPUs: first -> answer agent, other two -> memory manager
# ---------------------------------------------------------------------------
IFS=',' read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES:?CUDA_VISIBLE_DEVICES not set (run under sbatch with --gres=gpu:h200:3)}"
if [ "${MEMORY_ONLY:-0}" = "1" ]; then
    # MEMORY_ONLY=1 (2026-12-03): write the memory banks only, every GPU goes to the memory manager, no answer
    # agent is started and QA predictions stay empty (REMA_SKIP_QA); answer later from the dumped banks.
    export REMA_SKIP_QA=1
    AA_GPU=none
    MM_GPUS=$CUDA_VISIBLE_DEVICES
    MM_N_GPUS=${#GPUS[@]}
else
# 3 GPUs (default) -> 1 answer agent + 2 memory manager; 2 GPUs (e.g. --gres=gpu:h100:2) -> 1 + 1.
if [ "${#GPUS[@]}" -ne 3 ] && [ "${#GPUS[@]}" -ne 2 ]; then
    echo "[eval] ERROR: expected 2 or 3 GPUs, got CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
    exit 1
fi
AA_GPU=${GPUS[0]}
MM_GPUS=$(IFS=','; echo "${GPUS[*]:1}")
MM_N_GPUS=$(( ${#GPUS[@]} - 1 ))
fi
echo "[eval] node=$(hostname) job=$SLURM_JOB_ID answer-agent GPU=$AA_GPU memory-manager GPUs=$MM_GPUS"

export ANSWER_AGENT_MODEL=${ANSWER_AGENT_MODEL:-ahmedehabb/Memory-R2-answer-agent}
export MODEL_PATH_OVERRIDE=${MODEL_PATH_OVERRIDE:-ahmedehabb/Memory-R2}
if [ -n "${CKPT_TRAIN_JOB:-}" ]; then
    CKPT_EXP_DIR=$(ls -d "$SCRATCH"/checkpoints/curr_*_"${CKPT_TRAIN_JOB}"_* 2>/dev/null | head -1)
    [ -n "$CKPT_EXP_DIR" ] || { echo "[eval] ERROR: no checkpoint dir for training job $CKPT_TRAIN_JOB"; exit 1; }
fi
if [ -n "${CKPT_EXP_DIR:-}" ]; then
    if [ -z "${CKPT_STEP:-}" ] && [ ! -f "$CKPT_EXP_DIR/best_checkpoint_info.txt" ]; then
        echo "[eval] ERROR: no $CKPT_EXP_DIR/best_checkpoint_info.txt"
        exit 1
    fi
    EVAL_STEP=${CKPT_STEP:-$(cat "$CKPT_EXP_DIR/best_checkpoint_info.txt")}
    export MODEL_PATH_OVERRIDE=$CKPT_EXP_DIR/global_step_${EVAL_STEP}/hf_fixed
    echo "[eval] checkpoint: $MODEL_PATH_OVERRIDE"
    if [ "${SEGMENTS_FILE:-}" = "dyn" ]; then
        SEGMENTS_FILE=$CKPT_EXP_DIR/dyn_segments/step_${EVAL_STEP}.json
        [ -f "$SEGMENTS_FILE" ] || { echo "[eval] ERROR: no $SEGMENTS_FILE"; exit 1; }
    fi
    if [ ! -f "$MODEL_PATH_OVERRIDE/config.json" ]; then
        echo "[eval] ERROR: $MODEL_PATH_OVERRIDE is not a converted HF checkpoint"
        exit 1
    fi
fi
export RUN_TAG=${RUN_TAG:-memr2_paper}
export RUN_TS=$(date +%Y%m%d_%H%M%S)
# judge_llm.py caches answers by prompt hash only, so keep one cache per answer-agent model;
# a shared cache would hand one model's answers to another.
export OPENAI_CACHE_DIR=$SCRATCH/workspace/openai_cache/${ANSWER_AGENT_MODEL//\//__}

# Per-job rendezvous dir + port so stale files / other jobs on the node never get picked up.
export RENDEZVOUS_DIR=$SCRATCH/rendezvous/answer_agent_$SLURM_JOB_ID
export VLLM_PORT=$((20000 + SLURM_JOB_ID % 10000))
mkdir -p "$RENDEZVOUS_DIR"

# ---------------------------------------------------------------------------
# 0) Node-local env + caches. Importing torch/vllm/verl from the 72k-file conda env on GPFS
#    (once per process: answer agent, ray workers, ...) is a small-file storm that can stall
#    GPFS metadata (job 2838170 hung in D state at vLLM import). Unpack one big tarball to
#    local NVMe instead and keep compile/temp caches local too.
# ---------------------------------------------------------------------------
export NODE_LOCAL_DIR=/tmp/$USER/memr2_eval_$SLURM_JOB_ID
mkdir -p "$NODE_LOCAL_DIR"
if [ -f "$ENV_PACK" ]; then
    t0=$(date +%s)
    if ! zstd -q -dc "$ENV_PACK" | tar -xf - -C "$NODE_LOCAL_DIR"; then
        echo "[eval] ERROR: failed to unpack $ENV_PACK into $NODE_LOCAL_DIR"
        rm -rf "$NODE_LOCAL_DIR"
        exit 1
    fi
    export CONDA_ENV=$NODE_LOCAL_DIR/memory_r2
    echo "[eval] unpacked conda env to $CONDA_ENV in $(( $(date +%s) - t0 ))s"
else
    export CONDA_ENV=$SHARED_CONDA_ENV
    echo "[eval] WARNING: $ENV_PACK missing, importing from shared env $CONDA_ENV"
fi
export VLLM_CACHE_ROOT=$NODE_LOCAL_DIR/vllm_cache
export TORCHINDUCTOR_CACHE_DIR=$NODE_LOCAL_DIR/inductor_cache
export XDG_CACHE_HOME=$NODE_LOCAL_DIR/xdg_cache
mkdir -p "$VLLM_CACHE_ROOT" "$TORCHINDUCTOR_CACHE_DIR" "$XDG_CACHE_HOME"
# Seed vLLM's torch.compile cache from the shared one (~170 files) to skip recompiling.
cp -r "$HOME/.cache/vllm/." "$VLLM_CACHE_ROOT/" 2>/dev/null || true

# Eval data, regenerated per job (scratch cleanup emptied the shared processed/ dir on 2026-11-16).
export DATASET_DIR_OVERRIDE=$SCRATCH/data/locomo/processed_eval_$SLURM_JOB_ID
mkdir -p "$DATASET_DIR_OVERRIDE"
(cd "$REPO" && "$CONDA_ENV/bin/python" data/locomo/data_preprocess.py --max_sessions 32 \
    --seed "${EVAL_DATA_SEED:-2843377488}" --output_dir "$DATASET_DIR_OVERRIDE" \
    ${SEGMENTS_FILE:+--segments_file "$SEGMENTS_FILE"}) > "$SCRATCH/logs/eval_preprocess_$SLURM_JOB_ID.log" 2>&1 \
    || { echo "[eval] ERROR: preprocessing failed, see $SCRATCH/logs/eval_preprocess_$SLURM_JOB_ID.log"; exit 1; }
# EVAL_TEST_JSON: LoCoMo-format json (e.g. LongMemEval via scripts/data/lme_to_locomo.py) whose conversations ALL
# become the test split; train/val parquet stay the LoCoMo ones above (the trainer needs them to start).
if [ -n "${EVAL_TEST_JSON:-}" ]; then
    (cd "$REPO" && "$CONDA_ENV/bin/python" data/locomo/data_preprocess.py --max_sessions 32 \
        --seed "${EVAL_DATA_SEED:-2843377488}" --train_convs 0 --val_convs 0 --test_convs 1000000 \
        --input_json "$EVAL_TEST_JSON" --output_dir "$DATASET_DIR_OVERRIDE/ext_test") \
        >> "$SCRATCH/logs/eval_preprocess_$SLURM_JOB_ID.log" 2>&1 \
        || { echo "[eval] ERROR: preprocessing $EVAL_TEST_JSON failed"; exit 1; }
    cp "$DATASET_DIR_OVERRIDE/ext_test/test.parquet" "$DATASET_DIR_OVERRIDE/ext_test/test.json" "$DATASET_DIR_OVERRIDE/"
    echo "[eval] test split replaced by $EVAL_TEST_JSON"
fi
echo "[eval] eval data -> $DATASET_DIR_OVERRIDE ${SEGMENTS_FILE:+(segments: $SEGMENTS_FILE)}"

# ---------------------------------------------------------------------------
# 1) Answer agent on GPU 0
#    gpt-oss needs the vLLM 0.11 apptainer image (the env's vLLM 0.8.5 can't serve it), so it goes
#    through the training launcher (TP=1: the ~65GB MXFP4 weights leave plenty of KV cache on an H200);
#    that launcher writes no rendezvous file, so we write it here.
# ---------------------------------------------------------------------------
AA_PID=""
if [ "${MEMORY_ONLY:-0}" = "1" ]; then
    echo "[eval] MEMORY_ONLY=1: no answer agent"
elif [[ "$ANSWER_AGENT_MODEL" == *gpt-oss* ]]; then
    echo "$(hostname):${VLLM_PORT}" > "$RENDEZVOUS_DIR/server_0.txt"
    CUDA_VISIBLE_DEVICES=$AA_GPU VLLM_JUDGE_MODEL=$ANSWER_AGENT_MODEL VLLM_TENSOR_PARALLEL=1 \
        VLLM_BASE_PORT=$VLLM_PORT SERVER_LOG_DIR=$SCRATCH/logs/answer_agent_$SLURM_JOB_ID \
        bash "$SCRIPTS/train/vllm_server_gpt_oss.sh" \
        > "$SCRATCH/logs/answer_agent_$SLURM_JOB_ID.log" 2>&1 &
    # Same caps as training (train_memory_run.sh): gpt-oss reasons before answering.
    export ANSWER_AGENT_MAX_TOKENS=${ANSWER_AGENT_MAX_TOKENS:-4096}
    export ANSWER_AGENT_MAX_PROMPT_TOKENS=${ANSWER_AGENT_MAX_PROMPT_TOKENS:-12288}
else
    CUDA_VISIBLE_DEVICES=$AA_GPU HF_HUB_OFFLINE=${ANSWER_AGENT_HF_OFFLINE:-0} bash "$SCRIPTS/vllm_server_answer_agent.sh" \
        > "$SCRATCH/logs/answer_agent_$SLURM_JOB_ID.log" 2>&1 &
fi
[ "${MEMORY_ONLY:-0}" = "1" ] || AA_PID=$!
cleanup() {
    if [ -n "$AA_PID" ]; then
        pkill -P "$AA_PID" 2>/dev/null   # vllm + tee first, before they get reparented
        kill "$AA_PID" 2>/dev/null
    fi
    rm -rf "$RENDEZVOUS_DIR" "$NODE_LOCAL_DIR"
}
trap cleanup EXIT

# ---------------------------------------------------------------------------
# 2) Memory manager + test eval on GPUs 1,2
#    The client waits for the answer agent to become healthy (first run downloads ~15GB).
# ---------------------------------------------------------------------------
export OPENAI_JUDGE_MODEL=$ANSWER_AGENT_MODEL
export SERVER_WAIT_TIMEOUT=${SERVER_WAIT_TIMEOUT:-1800}
export N_GPUS=$MM_N_GPUS
export REMA_DUMP_QA=1
export VAL_KWARGS_N=${VAL_KWARGS_N:-1}
export REMA_QA_DUMP_DIR=$SCRATCH/qa_dumps
export REMA_DUMP_MEMOPS=${REMA_DUMP_MEMOPS:-1}

# Output length: upstream defaults unless MAX_OUTPUT_TOKENS is set (then it caps both models).
if [ -n "${MAX_OUTPUT_TOKENS:-}" ]; then
    export MAX_RESPONSE_LENGTH_OVERRIDE=$MAX_OUTPUT_TOKENS
    export ANSWER_AGENT_MAX_TOKENS=$MAX_OUTPUT_TOKENS
else
    export ANSWER_AGENT_MAX_TOKENS=${ANSWER_AGENT_MAX_TOKENS:-0}   # 0 = no max_tokens, as upstream
fi
export ANSWER_AGENT_MAX_PROMPT_TOKENS=${ANSWER_AGENT_MAX_PROMPT_TOKENS:-0}   # 0 = no prompt truncation, as upstream

# Memory: upstream settings (rollout gpu_memory_utilization=0.5, actor/ref resident on GPU).
# On 80GB H100s the FSDP actor+ref shards (~30GB reserved/GPU) left vLLM no KV cache at 0.5
# (job 2833514); a 141GB H200 leaves ~25GB/GPU of KV cache. If it still OOMs, MM_PARAM_OFFLOAD=1
# keeps actor/ref on CPU (test-only never trains; they're only moved to GPU to sync weights into vLLM).
MEM_OVERRIDES="actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEM_UTIL:-0.5}"
if [ -n "${MODEL_DTYPE:-}" ]; then
    MEM_OVERRIDES="$MEM_OVERRIDES actor_rollout_ref.rollout.dtype=$MODEL_DTYPE"
fi
if [ "${MM_PARAM_OFFLOAD:-0}" = "1" ]; then
    MEM_OVERRIDES="$MEM_OVERRIDES actor_rollout_ref.actor.fsdp_config.param_offload=True \
actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
actor_rollout_ref.ref.fsdp_config.param_offload=True"
fi
export EXTRA_HYDRA_OVERRIDES="$MEM_OVERRIDES ${EXTRA_HYDRA_OVERRIDES:-}"
echo "[eval] EXTRA_HYDRA_OVERRIDES=$EXTRA_HYDRA_OVERRIDES"

CUDA_VISIBLE_DEVICES=$MM_GPUS bash "$SCRIPTS/vllm_client_test_eval.sh"
EVAL_RC=$?
echo "[eval] test eval exited with rc=$EVAL_RC"

# ---------------------------------------------------------------------------
# 3) Score the dump (F1/BLEU; LLM judge only if LLM_JUDGE=1)
# ---------------------------------------------------------------------------
DUMP_ROOT=$REMA_QA_DUMP_DIR/${RUN_TAG}_${RUN_TS}/test/step_unknown
if [ -d "$DUMP_ROOT" ]; then
    JUDGE_FLAG=""
    if [ "${LLM_JUDGE:-0}" = "1" ]; then
        JUDGE_FLAG="--llm_judge"
        # Judge key/model come from LLM_JUDGE_* in .env; JUDGE_MODEL (env) overrides .env's LLM_JUDGE_MODEL.
        set -a; source "$REPO/.env" 2>/dev/null || true; set +a
        [ -n "${JUDGE_MODEL:-}" ] && export LLM_JUDGE_MODEL=$JUDGE_MODEL
    fi
    "$CONDA_ENV/bin/python" "$REPO/testing/pipeline_test_locomo_qa_dump/score_locomo_qa_dumps.py" \
        --dump_root "$DUMP_ROOT" \
        --output "$SCRATCH/results/${RUN_TAG}_${RUN_TS}.json" \
        $JUDGE_FLAG
else
    echo "[eval] WARNING: no QA dump at $DUMP_ROOT, skipping scoring"
fi

MEMOPS_DIR=$REMA_QA_DUMP_DIR/${RUN_TAG}_${RUN_TS}/memory_ops
if [ -d "$MEMOPS_DIR" ]; then
    echo "[eval] memory-op counts ($MEMOPS_DIR):"
    cat "$MEMOPS_DIR"/*.jsonl | "$CONDA_ENV/bin/python" -c '
import sys, json, collections
c = collections.Counter((d["op"], d["status"]) for d in map(json.loads, sys.stdin))
for (op, st), n in sorted(c.items()): print(f"  {op:12s} {st:8s} {n}")'
fi

# Memory-bank snapshots (one per chunk; highest chunk = final bank) live in the workspace cache;
# copy the human-readable JSONs next to the QA dump / memory ops.
BANK_SRC=$SCRATCH/workspace/memory/memory_cache_${SLURM_JOB_ID}_$(echo "$RUN_TAG" | tr -cs '[:alnum:]_-' '_')/test
BANK_DST=$REMA_QA_DUMP_DIR/${RUN_TAG}_${RUN_TS}/memory_bank
if [ -d "$BANK_SRC" ]; then
    mkdir -p "$BANK_DST"
    (cd "$BANK_SRC" && find . -name '*.json' -print0 | cpio -0pdm --quiet "$BANK_DST")
    for conv in "$BANK_DST"/epoch_*/*/; do   # any conv id (LongMemEval question ids too)
        conv=${conv%/}
        last=$(ls "$conv" | grep -E '^chunk_[0-9]+_idx_0\.json$' | sort -V | tail -1)
        [ -n "$last" ] && mkdir -p "$BANK_DST/final" && cp "$conv/$last" "$BANK_DST/final/$(basename "$conv").json"
    done
    echo "[eval] memory bank snapshots -> $BANK_DST (final banks in $BANK_DST/final/)"
else
    echo "[eval] WARNING: no memory-bank snapshots at $BANK_SRC"
fi

exit "$EVAL_RC"
