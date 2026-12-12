#!/bin/bash
# Generated from train/train_memory_run.sh: every path is user-side (see config.sh).
# Shared body of the memory-management training launchers (train_memory*.sbatch); sourced, not run.
# The launcher sets the resource layout first:
#   SERVER_NODE           host running the gpt-oss-120b answer agent
#   SERVER_SRUN_ARGS      srun options that place the server step on that node
#   SERVER_GPUS           GPUs on that node for gpt-oss; VLLM_TENSOR_PARALLEL per server
#   N_POLICY_GPUS         GPUs of the batch step used for policy training
#   POLICY_EXTRA_FLAGS    extra hydra overrides for the policy (may be empty)
#   ANSWER_AGENT_TIMESHARE=1 instead runs gpt-oss on the policy GPUs of the batch step, started before each
#   reward phase and stopped before each policy phase (rema_trainer/answer_agent_timeshare.py); then
#   SERVER_NODE / SERVER_SRUN_ARGS are unused and SERVER_GPUS must equal N_POLICY_GPUS.
#   ANSWER_AGENT_LOCAL=1 instead runs gpt-oss inside the batch step, on the last SERVER_GPUS of its GPUs;
#   the policy gets the first N_POLICY_GPUS. Then SERVER_NODE / SERVER_SRUN_ARGS are unused.
# Training config follows src/scripts/examples/_curriculum_learning.sh; see train_memory.sbatch.

set -uo pipefail
# A test-only job whose checkpoint root came out empty or wrong must not fall through to full training.
if [ -n "${TEST_ONLY_CKPT_ROOT+x}" ] && [ ! -d "${TEST_ONLY_CKPT_ROOT}/global_step_${TEST_STEPS%% *}" ]; then
    echo "[train] ERROR: TEST_ONLY_CKPT_ROOT='${TEST_ONLY_CKPT_ROOT}' has no global_step_${TEST_STEPS:-?}; not training"
    exit 1
fi
ANSWER_AGENT_TIMESHARE=${ANSWER_AGENT_TIMESHARE:-0}
ANSWER_AGENT_LOCAL=${ANSWER_AGENT_LOCAL:-0}
: "${SERVER_GPUS:?}" "${VLLM_TENSOR_PARALLEL:?}" "${N_POLICY_GPUS:?}"
if [ "$ANSWER_AGENT_TIMESHARE" != "1" ] && [ "$ANSWER_AGENT_LOCAL" != "1" ]; then
    : "${SERVER_NODE:?}" "${SERVER_SRUN_ARGS:?}"
fi
POLICY_EXTRA_FLAGS=${POLICY_EXTRA_FLAGS:-}
# Experiment-specific hydra overrides (training and final test) and a run-name suffix for them.
EXTRA_FLAGS=${EXTRA_FLAGS:-}
EXP_TAG=${EXP_TAG:-}
# Policy-loss ratio/clip granularity (token|turn) and aggregation (turn|trajectory|token|seq-sum-norm).
# Dr. GRPO: CLIP_MODE=token AGG_MODE=seq-sum-norm with +actor_rollout_ref.actor.loss_scale_factor in EXTRA_FLAGS.
CLIP_MODE=${CLIP_MODE:-turn}
AGG_MODE=${AGG_MODE:-turn}
# Set (e.g. 0.99) to generate the fact-extraction role with an EMA of the policy weights; the final
# test then loads the EMA saved with the best checkpoint.
EMA_MOMENTUM=${EMA_MOMENTUM:-}

source "${CODE_ROOT:?export CODE_ROOT=<repo checkout>}/memory_budget_evtmix/scripts/config.sh"
memr2_check_paths || exit 1
memr2_activate
memr2_load_keys || exit 1
TRAIN_SCRIPTS=$MINE_SCRIPTS
SCRATCH=$BIG_WORK
WORKSPACE=$SCRATCH/workspace
GPFS_CONDA_ENV=$CONDA_ENV
ENV_PACK=$SCRATCH/envpack/none   # no packed env: import straight from the memr2 env

export JOB_ID=$SLURM_JOB_ID
export LOG_DIR=$SMALL_WORK/logs/$JOB_ID
mkdir -p "$LOG_DIR"

# ---------------------------------------------------------------------------
# 1) gpt-oss-120b answer agent (launched as its own srun step on $SERVER_NODE,
#    or in timeshare mode by the trainer itself on the policy GPUs)
# ---------------------------------------------------------------------------
VLLM_JUDGE_MODEL=openai/gpt-oss-120b
export VLLM_TENSOR_PARALLEL
export VLLM_BASE_PORT=$((20000 + JOB_ID % 10000))
export SERVER_LOG_DIR=$LOG_DIR
NUM_SERVERS=$((SERVER_GPUS / VLLM_TENSOR_PARALLEL))
export NODE_LOCAL_DIR=/tmp/$USER/memr2_train_$JOB_ID

if [ "$ANSWER_AGENT_TIMESHARE" = "1" ]; then
    echo "[train] job=$JOB_ID policy GPUs=$N_POLICY_GPUS, answer agent time-shares them"
    if [ "$SERVER_GPUS" != "$N_POLICY_GPUS" ]; then
        echo "[train] ERROR: timeshare needs SERVER_GPUS ($SERVER_GPUS) == N_POLICY_GPUS ($N_POLICY_GPUS)"
        exit 1
    fi
    export ANSWER_AGENT_TIMESHARE
    export ANSWER_AGENT_LAUNCH_SCRIPT=$TRAIN_SCRIPTS/vllm_server_gpt_oss.sh
    export ANSWER_AGENT_GPUS=${CUDA_VISIBLE_DEVICES:?CUDA_VISIBLE_DEVICES not set}
    export ANSWER_AGENT_LOG=$LOG_DIR/gpt_oss_launcher.log
    export ANSWER_AGENT_STARTUP_TIMEOUT=${SERVER_WAIT_TIMEOUT:-3600}
    # Keeps vLLM's compile caches across the per-step server restarts.
    export GPT_OSS_CACHE_DIR=$NODE_LOCAL_DIR/gpt_oss_cache
    SERVER_PID=""
elif [ "$ANSWER_AGENT_LOCAL" = "1" ]; then
    IFS=',' read -ra JOB_GPUS <<< "${CUDA_VISIBLE_DEVICES:?CUDA_VISIBLE_DEVICES not set}"
    if [ "${#JOB_GPUS[@]}" -ne $((N_POLICY_GPUS + SERVER_GPUS)) ]; then
        echo "[train] ERROR: local answer agent needs N_POLICY_GPUS + SERVER_GPUS = ${#JOB_GPUS[@]} job GPUs"
        exit 1
    fi
    POLICY_GPU_LIST=$(IFS=','; echo "${JOB_GPUS[*]:0:$N_POLICY_GPUS}")
    SERVER_GPU_LIST=$(IFS=','; echo "${JOB_GPUS[*]:$N_POLICY_GPUS}")
    SERVER_NODE=127.0.0.1
    echo "[train] job=$JOB_ID policy GPUs=$POLICY_GPU_LIST answer-agent GPUs=$SERVER_GPU_LIST (same node)"
    CUDA_VISIBLE_DEVICES=$SERVER_GPU_LIST \
        bash "$TRAIN_SCRIPTS/vllm_server_gpt_oss.sh" > "$LOG_DIR/gpt_oss_launcher.log" 2>&1 &
    SERVER_PID=$!
    export CUDA_VISIBLE_DEVICES=$POLICY_GPU_LIST
else
    echo "[train] job=$JOB_ID policy GPUs=$N_POLICY_GPUS answer-agent node=$SERVER_NODE"
    srun $SERVER_SRUN_ARGS \
        bash "$TRAIN_SCRIPTS/vllm_server_gpt_oss.sh" > "$LOG_DIR/gpt_oss_launcher.log" 2>&1 &
    SERVER_PID=$!
fi

cleanup() {
    [ -n "$SERVER_PID" ] && kill "$SERVER_PID" 2>/dev/null
    rm -rf "$NODE_LOCAL_DIR"
}
trap cleanup EXIT

# ---------------------------------------------------------------------------
# 2) Node-local conda env + caches on the training node (GPFS small-file I/O, see eval_locomo.sbatch)
# ---------------------------------------------------------------------------
mkdir -p "$NODE_LOCAL_DIR"
if [ -f "$ENV_PACK" ]; then
    t0=$(date +%s)
    if ! zstd -q -dc "$ENV_PACK" | tar -xf - -C "$NODE_LOCAL_DIR"; then
        echo "[train] ERROR: failed to unpack $ENV_PACK into $NODE_LOCAL_DIR"
        exit 1
    fi
    CONDA_ENV=$NODE_LOCAL_DIR/memory_r2
    echo "[train] unpacked conda env to $CONDA_ENV in $(( $(date +%s) - t0 ))s"
else
    CONDA_ENV=$GPFS_CONDA_ENV
    echo "[train] WARNING: $ENV_PACK missing, importing from GPFS env $CONDA_ENV"
fi
export PATH="$CONDA_ENV/bin:$PATH"

# Time-shared answer agent restarts every step: copy the frozen gpt-oss weights (HF format only, ~61GB;
# original/ is skipped) to node-local disk once, so restarts don't re-read GPFS. Falls back to the HF cache.
if [ "$ANSWER_AGENT_TIMESHARE" = "1" ]; then
    GPT_OSS_SNAPSHOT=$(ls -d $HF_BIG/hub/models--${VLLM_JUDGE_MODEL//\//--}/snapshots/*/ | head -1)
    GPT_OSS_LOCAL=$NODE_LOCAL_DIR/gpt_oss_model
    need_kb=$(( $(du -sLk --exclude=original "$GPT_OSS_SNAPSHOT" | cut -f1) + 20 * 1024 * 1024 ))
    free_kb=$(df -Pk "$NODE_LOCAL_DIR" | awk 'NR==2 {print $4}')
    echo "[train] node-local disk: $(df -PhT "$NODE_LOCAL_DIR" | awk 'NR==2 {print $2, $5" free of "$3}')"
    t0=$(date +%s)
    if [ "$free_kb" -gt "$need_kb" ] && mkdir -p "$GPT_OSS_LOCAL" \
        && rsync -aL --exclude=original/ "$GPT_OSS_SNAPSHOT" "$GPT_OSS_LOCAL/"; then
        export GPT_OSS_MODEL_DIR=$GPT_OSS_LOCAL
        echo "[train] copied gpt-oss weights to $GPT_OSS_LOCAL in $(( $(date +%s) - t0 ))s"
    else
        rm -rf "$GPT_OSS_LOCAL"
        echo "[train] WARNING: could not copy gpt-oss weights to node-local disk (free ${free_kb}KB, need ${need_kb}KB), serving from GPFS"
    fi
fi

export VLLM_CACHE_ROOT=$NODE_LOCAL_DIR/vllm_cache
export TORCHINDUCTOR_CACHE_DIR=$NODE_LOCAL_DIR/inductor_cache
export XDG_CACHE_HOME=$NODE_LOCAL_DIR/xdg_cache
cp -r "$HOME/.cache/vllm/." "$VLLM_CACHE_ROOT/" 2>/dev/null || true

export DATASET_DIR=$SCRATCH/data/locomo/processed_train_$JOB_ID
export TMPDIR=$NODE_LOCAL_DIR/tmp
export RAY_TMPDIR=/tmp/$USER/ray_$JOB_ID
export SCRATCH_DIR=$WORKSPACE/verl_$JOB_ID
export HF_HOME=$HF_BIG
export HF_DATASETS_CACHE=$WORKSPACE/hf_datasets
export TRITON_HOME=$NODE_LOCAL_DIR/trition
export TRITON_DUMP_DIR=$NODE_LOCAL_DIR/trition_dump
export EMBEDDING_CACHE_DIR=$WORKSPACE/embedding_cache
export MEMORY_CACHE_DIR=$WORKSPACE/memory/memory_cache_$JOB_ID/train
export MEMORY_CACHE_DIR_VAL=$WORKSPACE/memory/memory_cache_$JOB_ID/validation
export MEMORY_CACHE_DIR_TEST=$WORKSPACE/memory/memory_cache_$JOB_ID/test
# judge_llm.py caches answers by prompt hash only: keep one cache per answer-agent model.
export OPENAI_CACHE_DIR=$WORKSPACE/openai_cache/${VLLM_JUDGE_MODEL//\//__}
export TEACHER_CACHE_DIR=$WORKSPACE/teacher_cache
mkdir -p $DATASET_DIR $TMPDIR $RAY_TMPDIR $SCRATCH_DIR $HF_HOME $HF_DATASETS_CACHE $TRITON_HOME $TRITON_DUMP_DIR \
         $EMBEDDING_CACHE_DIR $MEMORY_CACHE_DIR $MEMORY_CACHE_DIR_VAL $MEMORY_CACHE_DIR_TEST \
         $OPENAI_CACHE_DIR $TEACHER_CACHE_DIR

# Fix DATA_SEED to compare runs on the same conversation split.
export DATA_SEED=${DATA_SEED:-$(echo "$JOB_ID" | cksum | awk '{print $1}')}
echo "[train] DATA_SEED=$DATA_SEED"

export HYDRA_FULL_ERROR=1
# HF_TOKEN optional, OPENAI_API_KEY (embeddings) from KEY_FILE, W&B optional: see memr2_load_keys.
unset ROCR_VISIBLE_DEVICES

cd "$REPO"

# ---------------------------------------------------------------------------
# 3) Wait for the answer-agent servers (first load reads ~65GB from GPFS)
# ---------------------------------------------------------------------------
SERVER_WAIT_TIMEOUT=${SERVER_WAIT_TIMEOUT:-3600}
BASE_URLS=""
for ((i = 0; i < NUM_SERVERS; i++)); do
    if [ "$ANSWER_AGENT_TIMESHARE" = "1" ]; then
        # Not up yet: the trainer starts them on this node at the first reward call.
        BASE_URLS="${BASE_URLS:+$BASE_URLS,}http://127.0.0.1:$((VLLM_BASE_PORT + i))/v1"
        continue
    fi
    URL="http://$SERVER_NODE:$((VLLM_BASE_PORT + i))/v1"
    elapsed=0
    until curl -sf "$URL/models" > /dev/null 2>&1; do
        if ! kill -0 "$SERVER_PID" 2>/dev/null; then
            echo "[train] ERROR: gpt-oss server step exited; see $LOG_DIR/gpt_oss_server_*.log"
            exit 1
        fi
        if [ "$elapsed" -ge "$SERVER_WAIT_TIMEOUT" ]; then
            echo "[train] ERROR: $URL not healthy after ${SERVER_WAIT_TIMEOUT}s"
            exit 1
        fi
        sleep 10
        elapsed=$((elapsed + 10))
    done
    echo "[train] answer agent $i ready at $URL"
    BASE_URLS="${BASE_URLS:+$BASE_URLS,}$URL"
done

export JUDGE_PROVIDER=openai
export JUDGE_BASE_URLS="$BASE_URLS"
export JUDGE_API_KEY=EMPTY
export OPENAI_JUDGE_MODEL=$VLLM_JUDGE_MODEL
# gpt-oss spends output tokens on reasoning before the answer; the 1024 default can cut it off.
export ANSWER_AGENT_MAX_TOKENS=${ANSWER_AGENT_MAX_TOKENS:-4096}
export ANSWER_AGENT_MAX_PROMPT_TOKENS=${ANSWER_AGENT_MAX_PROMPT_TOKENS:-12288}

# ---------------------------------------------------------------------------
# 4) Training (flags as in _curriculum_learning.sh)
# ---------------------------------------------------------------------------
export PROJECT_NAME="rema-curriculum-v1"
# Checkpoints go to scratch (the project dir hit its quota). One subdir per experiment.
export CKPT_DIR=${CKPT_DIR:-$BIG_WORK/checkpoints}
export BASE_MODEL="$QWEN7B"   # local snapshot of Qwen/Qwen2.5-7B-Instruct
# Set INIT_MODEL_PATH (an HF dir, e.g. a stage's global_step_N/hf_fixed) to start from a trained checkpoint;
# the reference policy follows actor_rollout_ref.model.path, so KL is taken against it too.
CURRENT_MODEL_PATH=${INIT_MODEL_PATH:-$BASE_MODEL}

MAX_NUM_TURNS=4
NUM_TRAIN_CONVS=2
NUM_VAL_CONVS=1
NUM_TEST_CONVS=7
algorithm=grpo
num_rollouts=8
max_prompt_length=16384
max_response_length=2048
use_kl_loss=True
kl_loss_coef=0.01
use_kl_in_reward=False
kl_coef=0.0005
LAM_TOKEN_LEVEL=1.0
GAMMA_TURN_LEVEL=1.0
REPLAY_MIX_RATIO=0
TEST_SAVE_FREQ=5
NUM_EPOCHS=${NUM_EPOCHS:-50}
PPO_EPOCHS=2
REWARD_TYPE=persession
COMPRESSION_PENALTY=${COMPRESSION_PENALTY:-0.3}
CLIP_RATIO=0.2
STAGE_LR="2e-6"

FAST_EXPERIMENT=${FAST_EXPERIMENT:-1}
if [ "$FAST_EXPERIMENT" = "1" ]; then
    export REMA_REWARD_MAX_QA_TRAIN_INNER=${REMA_REWARD_MAX_QA_TRAIN_INNER:-16}
    export REMA_REWARD_MAX_QA_TRAIN_TERMINAL=${REMA_REWARD_MAX_QA_TRAIN_TERMINAL:-64}
    export REMA_REWARD_MAX_QA_EVAL=${REMA_REWARD_MAX_QA_EVAL:-0}
    export REMA_REWARD_QA_SAMPLE_STRATEGY=${REMA_REWARD_QA_SAMPLE_STRATEGY:-random}
    export REMA_REWARD_SAME_QAS_ACROSS_ROLLOUTS=${REMA_REWARD_SAME_QAS_ACROSS_ROLLOUTS:-1}
    export REMA_REWARD_QA_SAMPLE_SEED=${REMA_REWARD_QA_SAMPLE_SEED:-12345}
    export REMA_REWARD_MAX_OUTER_WORKERS=${REMA_REWARD_MAX_OUTER_WORKERS:-8}
    export REMA_REWARD_MAX_INNER_WORKERS=${REMA_REWARD_MAX_INNER_WORKERS:-4}
    export REMA_REWARD_TIMEOUT_S=${REMA_REWARD_TIMEOUT_S:-600}
fi

STAGES=(${STAGES_OVERRIDE:-32})
INNER_GPRO_FRAC=0.25

# Flags shared by the training and final-test runs (rebuilt per run, since the model path changes).
set_common_flags() {
    COMMON_FLAGS=(
        +actor_rollout_ref.rollout.inner_sampling_fraction=$INNER_GPRO_FRAC
        +actor_rollout_ref.rollout.inner_n=4
        +algorithm.use_bilevel_gae=False
        actor_rollout_ref.actor.ppo_epochs=$PPO_EPOCHS
        +trainer.rewardtype=$REWARD_TYPE
        +trainer.compression_penalty=$COMPRESSION_PENALTY
        trainer.project_name=$PROJECT_NAME
        trainer.nnodes=1
        trainer.n_gpus_per_node=$N_POLICY_GPUS
        +trainer.replay_mix_ratio=$REPLAY_MIX_RATIO
        +trainer.replay_strategy=uniform
        +trainer.replay_buffer_size=0
        data.train_files=$DATASET_DIR/train.parquet
        data.val_files=$DATASET_DIR/val.parquet
        data.val_batch_size=$NUM_VAL_CONVS
        +data.test_files=$DATASET_DIR/test.parquet
        +data.test_batch_size=$NUM_TEST_CONVS
        data.train_batch_size=$NUM_TRAIN_CONVS
        data.max_prompt_length=$max_prompt_length
        data.max_response_length=$max_response_length
        actor_rollout_ref.rollout.prompt_length=$max_prompt_length
        actor_rollout_ref.rollout.response_length=$max_response_length
        data.shuffle=False
        actor_rollout_ref.model.path=$CURRENT_MODEL_PATH
        actor_rollout_ref.model.use_remove_padding=True
        actor_rollout_ref.actor.use_dynamic_bsz=True
        actor_rollout_ref.actor.use_kl_loss=$use_kl_loss
        actor_rollout_ref.actor.kl_loss_coef=$kl_loss_coef
        actor_rollout_ref.actor.kl_loss_type=low_var_kl
        algorithm.use_kl_in_reward=$use_kl_in_reward
        algorithm.kl_ctrl.kl_coef=$kl_coef
        algorithm.lam_token_level=$LAM_TOKEN_LEVEL
        algorithm.gamma_turn_level=$GAMMA_TURN_LEVEL
        actor_rollout_ref.actor.entropy_coeff=0.001
        actor_rollout_ref.actor.ulysses_sequence_parallel_size=1
        actor_rollout_ref.actor.ppo_mini_batch_size=32
        actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8
        actor_rollout_ref.actor.clip_ratio=$CLIP_RATIO
        actor_rollout_ref.actor.clip_mode=$CLIP_MODE
        actor_rollout_ref.actor.agg_mode=$AGG_MODE
        actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8
        actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8
        actor_rollout_ref.rollout.tensor_model_parallel_size=1
        actor_rollout_ref.rollout.max_num_batched_tokens=$(((max_prompt_length + max_response_length) * 2))
        actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$(((max_prompt_length + max_response_length) * 2))
        actor_rollout_ref.rollout.max_num_turns=$MAX_NUM_TURNS
        actor_rollout_ref.rollout.n=$num_rollouts
        actor_rollout_ref.rollout.stop_when_truncated=True
        actor_rollout_ref.actor.optim.lr=$STAGE_LR
        +trainer.val_before_train=True
        +trainer.val_only=False
        +trainer.save_val_generations=True
        +trainer.save_train_generations=True
        trainer.test_freq=$TEST_SAVE_FREQ
        trainer.save_freq=$TEST_SAVE_FREQ
        trainer.remove_previous_ckpt_in_save=False
        trainer.total_epochs=$NUM_EPOCHS
        trainer.total_training_steps=$NUM_EPOCHS
        algorithm.adv_estimator=$algorithm
        reward_model.reward_manager=rema
        reward_model.mask_unfinished_reward=True
        algorithm.filter_groups.enable=True
        trainer.logger=$MEMR2_LOGGER
        $POLICY_EXTRA_FLAGS
        $EXTRA_FLAGS
        ${EMA_MOMENTUM:++actor_rollout_ref.ema_momentum=$EMA_MOMENTUM}
    )
}

preprocess() {
    python data/locomo/data_preprocess.py --max_sessions "$1" \
        --train_convs $NUM_TRAIN_CONVS --val_convs $NUM_VAL_CONVS --test_convs $NUM_TEST_CONVS \
        --seed $DATA_SEED --output_dir "$DATASET_DIR"
}

# TEST_ONLY_CKPT_ROOT=<run checkpoint dir> TEST_STEPS="5 10": skip training, only test those saved steps.
if [ -n "${TEST_ONLY_CKPT_ROOT:-}" ]; then STAGES=(); fi
for STAGE_SESSIONS in "${STAGES[@]}"; do
    echo "[train] STARTING STAGE: $STAGE_SESSIONS sessions (model: $CURRENT_MODEL_PATH)"

    export STAGE_EXP_NAME="curr_${STAGE_SESSIONS}sess_${JOB_ID}_${MAX_NUM_TURNS}turns_${PPO_EPOCHS}ppo_Kl${kl_loss_coef}_${REWARD_TYPE}_${COMPRESSION_PENALTY}addcomp_turn_${algorithm}_${NUM_TRAIN_CONVS}convs${num_rollouts}r_innergrpo${INNER_GPRO_FRAC}sampleQA_vanillaoss120b${EXP_TAG:+_$EXP_TAG}"
    export HYDRA_RUN_DIR=$WORKSPACE/hydra_${STAGE_EXP_NAME}
    mkdir -p "$HYDRA_RUN_DIR"

    set_common_flags
    preprocess "$STAGE_SESSIONS" || { echo "[train] ERROR: preprocessing failed"; exit 1; }

    PYTHONUNBUFFERED=1 python -m verl.rema_trainer.main_ppo \
        +trainer.insert_penalty=0 \
        +trainer.update_bonus=${UPDATE_BONUS:-0} \
        +trainer.delete_bonus=${DELETE_BONUS:-0} \
        +trainer.compression_penalty_warmup_steps=${COMP_WARMUP_STEPS:-0} \
        "${COMMON_FLAGS[@]}" \
        trainer.experiment_name=$STAGE_EXP_NAME \
        trainer.default_local_dir=$CKPT_DIR/$STAGE_EXP_NAME \
        +trainer.max_sessions=$STAGE_SESSIONS \
        actor_rollout_ref.rollout.val_kwargs.n=2 \
        +trainer.test_only=False \
        +trainer.test_after_train=False \
        hydra.run.dir=$HYDRA_RUN_DIR 2>&1 | tee "$LOG_DIR/${STAGE_EXP_NAME}.log"

    # Warm-start the next stage from this stage's best-on-val checkpoint.
    CHECKPOINT_ROOT="$CKPT_DIR/$STAGE_EXP_NAME"
    ITER_FILE="$CHECKPOINT_ROOT/best_checkpoint_info.txt"
    if [ ! -f "$ITER_FILE" ]; then
        echo "[train] ERROR: no $ITER_FILE for stage $STAGE_SESSIONS"
        exit 1
    fi
    BEST_STEP=$(cat "$ITER_FILE")
    SHARDED_PATH="$CHECKPOINT_ROOT/global_step_${BEST_STEP}/actor"
    CONSOLIDATED_PATH="$CHECKPOINT_ROOT/global_step_${BEST_STEP}/hf_fixed"
    python convert_fsdp_to_hf.py \
        --fsdp_checkpoint_path "$SHARDED_PATH" \
        --huggingface_model_path "$SHARDED_PATH/huggingface" \
        --output_path "$CONSOLIDATED_PATH" \
        --world_size $N_POLICY_GPUS || { echo "[train] ERROR: FSDP->HF conversion failed"; exit 1; }
    CURRENT_MODEL_PATH=$CONSOLIDATED_PATH
    echo "[train] stage $STAGE_SESSIONS complete (best step $BEST_STEP). Next model: $CURRENT_MODEL_PATH"
done

# ---------------------------------------------------------------------------
# 5) Final test on all 32 sessions: the best-validation step AND the last step (if different),
#    so every run reports both. Each test log: $LOG_DIR/TEST[_stepN]_<run>.log
# ---------------------------------------------------------------------------
convert_step() {   # $1 = checkpoint root, $2 = step -> echoes hf_fixed path
    local sharded="$1/global_step_$2/actor" out="$1/global_step_$2/hf_fixed"
    if [ ! -f "$out/config.json" ]; then
        python convert_fsdp_to_hf.py --fsdp_checkpoint_path "$sharded" \
            --huggingface_model_path "$sharded/huggingface" --output_path "$out" \
            --world_size $N_POLICY_GPUS >&2 || return 1
    fi
    echo "$out"
}

# Test-time memory-manager limits. Default = training (4 turns, 16384 / 2048). TEST_MAX_NUM_TURNS=6 etc.
# matches eval_locomo.sbatch (vllm_client_test_eval.sh: 6 turns, 28672 / 4096); the test name gets _test<N>turns.
TEST_MAX_NUM_TURNS=${TEST_MAX_NUM_TURNS:-}
TEST_PROMPT_LENGTH=${TEST_PROMPT_LENGTH:-}
TEST_RESPONSE_LENGTH=${TEST_RESPONSE_LENGTH:-}
run_test() {       # $1 = hf model path, $2 = test experiment name
    CURRENT_MODEL_PATH=$1
    local tr_turns=$MAX_NUM_TURNS tr_p=$max_prompt_length tr_r=$max_response_length
    MAX_NUM_TURNS=${TEST_MAX_NUM_TURNS:-$MAX_NUM_TURNS}
    max_prompt_length=${TEST_PROMPT_LENGTH:-$max_prompt_length}
    max_response_length=${TEST_RESPONSE_LENGTH:-$max_response_length}
    set_common_flags
    MAX_NUM_TURNS=$tr_turns max_prompt_length=$tr_p max_response_length=$tr_r
    export TEST_EXP_NAME=$2${TEST_MAX_NUM_TURNS:+_test${TEST_MAX_NUM_TURNS}turns}
    echo "[train] test limits: turns=${TEST_MAX_NUM_TURNS:-$MAX_NUM_TURNS} prompt=${TEST_PROMPT_LENGTH:-$max_prompt_length} response=${TEST_RESPONSE_LENGTH:-$max_response_length}"
    export HYDRA_RUN_DIR=$WORKSPACE/hydra_${TEST_EXP_NAME}
    mkdir -p "$HYDRA_RUN_DIR"
    echo "[train] TEST $TEST_EXP_NAME (model: $CURRENT_MODEL_PATH)"
    PYTHONUNBUFFERED=1 python -m verl.rema_trainer.main_ppo \
        "${COMMON_FLAGS[@]}" \
        trainer.experiment_name=$TEST_EXP_NAME \
        trainer.default_local_dir=$CKPT_DIR/$TEST_EXP_NAME \
        +trainer.max_sessions=32 \
        actor_rollout_ref.rollout.val_kwargs.n=1 \
        +trainer.test_only=True \
        ${EMA_MOMENTUM:++actor_rollout_ref.ema_init_path=$SHARDED_PATH} \
        hydra.run.dir=$HYDRA_RUN_DIR 2>&1 | tee "$LOG_DIR/${TEST_EXP_NAME}.log"
    free_job_gpus
}

# The timeshare gpt-oss server is started inside the Ray TaskRunner, whose atexit stop() does not run when Ray
# tears the actor down, so it outlives the test and the next test OOMs on load (N2 step-10, job 33551452).
# Kill this job's leftover vLLM processes (matched by Slurm cgroup, so nothing outside this job is touched)
# and wait until the GPUs are empty.
free_job_gpus() {
    local pid pids="" t=0
    for pid in $(pgrep -u "$USER" -f 'vllm|vllm_server_gpt_oss'); do
        grep -q "job_${SLURM_JOB_ID}[/]" /proc/$pid/cgroup 2>/dev/null && pids="$pids $pid"
    done
    if [ -n "$pids" ]; then
        echo "[train] stopping leftover answer-agent processes:$pids"
        kill $pids 2>/dev/null; sleep 20; kill -9 $pids 2>/dev/null
    fi
    while nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 2000 {f=1} END {exit !f}'; do
        [ $t -ge 300 ] && { echo "[train] WARNING: GPUs still in use after 300s"; nvidia-smi; break; }
        sleep 10; t=$((t + 10))
    done
}

echo "[train] STARTING FINAL TEST ON 32 SESSIONS"
preprocess 32 || { echo "[train] ERROR: preprocessing failed"; exit 1; }

if [ -n "${TEST_ONLY_CKPT_ROOT:-}" ]; then
    RUN_NAME=$(basename "$TEST_ONLY_CKPT_ROOT")
    for s in ${TEST_STEPS:?set TEST_STEPS, e.g. \"10\"}; do
        HF=$(convert_step "$TEST_ONLY_CKPT_ROOT" "$s") || { echo "[train] ERROR: conversion of step $s failed"; exit 1; }
        run_test "$HF" "TEST_step${s}_${RUN_NAME}"
    done
    echo "[train] TEST-ONLY RUN COMPLETE"
    exit 0
fi

# best-validation step (already converted above)
run_test "$CURRENT_MODEL_PATH" "TEST_${STAGE_EXP_NAME}"

# last saved step, if validation picked an earlier one
LAST_STEP=$(ls -d "$CHECKPOINT_ROOT"/global_step_* 2>/dev/null | sed 's/.*global_step_//' | sort -n | tail -1)
if [ -n "$LAST_STEP" ] && [ "$LAST_STEP" != "$BEST_STEP" ]; then
    echo "[train] best step $BEST_STEP != last step $LAST_STEP: also testing step $LAST_STEP"
    HF_LAST=$(convert_step "$CHECKPOINT_ROOT" "$LAST_STEP") || { echo "[train] ERROR: conversion of step $LAST_STEP failed"; exit 1; }
    run_test "$HF_LAST" "TEST_step${LAST_STEP}_${STAGE_EXP_NAME}"
fi

echo "[train] ALL STAGES AND FINAL TEST COMPLETE"

# Optional (DROP_SHARDS=1): free group scratch once every test passed. Removes the FSDP actor + optimizer shards
# (~85 GB per saved step) and keeps global_step_*/hf_fixed (~15 GB), which is all E2 / OOD evaluation needs.
# Training can no longer be resumed from this run afterwards.
if [ "${DROP_SHARDS:-0}" = "1" ]; then
    case "$CHECKPOINT_ROOT" in
        */checkpoints/*curr_8sess_${JOB_ID}_*)
            for sh in "$CHECKPOINT_ROOT"/global_step_*/actor; do
                [ -d "$sh" ] || continue
                if [ -f "$(dirname "$sh")/hf_fixed/config.json" ] || [ ! -d "$(dirname "$sh")/hf_fixed" ]; then
                    echo "[train] DROP_SHARDS: removing $(du -sh "$sh" | cut -f1) $sh"; rm -rf --one-file-system "$sh"
                fi
            done ;;
        *) echo "[train] DROP_SHARDS: refusing unexpected CHECKPOINT_ROOT=$CHECKPOINT_ROOT" ;;
    esac
fi
