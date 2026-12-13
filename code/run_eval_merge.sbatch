#!/bin/bash
# Held-out LoCoMo test (7 convs x 16 sessions, 719 QAs, greedy, n=1) with the SAME lengths, chunks,
# date fixes and dedup as training. Answers: aa_grpo. Judge: gpt-4o-mini.
#   sbatch run_eval_merge.sbatch base vu:10 vu:20 vu:30 random:10 random:20 random:30
# A tag is base (hf_fixed), fast1, or <mode>:<step> = checkpoint of run merge_<mode>.
# Results: $S/eval_merge/test_results/<tag>.json and <tag>_judge.json. Earlier results are not touched.
#SBATCH -J memr2_evalm
#SBATCH -p gpu_h200
#SBATCH --gres=gpu:h200:3
#SBATCH -c 16
#SBATCH --mem=240G
#SBATCH -t 0-10:00:00
#SBATCH -o /nfs/roberts/project/cpsc4880/cpsc4880_hw627/memory-r2-next/logs/eval_%j.out
set -eo pipefail
P=/nfs/roberts/project/cpsc4880/cpsc4880_hw627
S=/nfs/roberts/scratch/cpsc4880/cpsc4880_hw627/memory2
SS=/nfs/roberts/scratch/cpsc4880/cpsc4880_hw627
PY=$P/envs/rema/bin/python
TAGS=("$@")
if [[ ${#TAGS[@]} -eq 0 ]]; then echo "usage: $0 base vu:30 random:30 ..."; exit 2; fi
OUT=$S/eval_merge/test_results; DUMPS=$S/eval_merge/qa_dumps; MODELS=$S/eval_merge/models

ckpt_of() {  # tag -> checkpoint dir ("" for ready HF models)
  case "$1" in
    base|fast1) echo "" ;;
    *:*) echo "$S/checkpoints/verl_examples/merge_${1%%:*}/global_step_${1##*:}/reasoning/actor" ;;
    *) echo "unknown tag $1" >&2; return 1 ;;
  esac
}
name_of() { echo "${1/:/_step}"; }
model_of() {
  case "$1" in
    base) echo "$S/hf_fixed" ;;
    fast1) echo "$S/eval/models/fast1_step30_hf" ;;
    *) echo "$MODELS/$(name_of "$1")_hf" ;;
  esac
}
# check every tag before any GPU work
for tag in "${TAGS[@]}"; do
  c=$(ckpt_of "$tag")
  if [[ -n "$c" ]]; then
    [[ -f "$(model_of "$tag")/config.json" || -d "$c" ]] || { echo "no checkpoint for $tag: $c"; exit 2; }
  else
    [[ -f "$(model_of "$tag")/config.json" ]] || { echo "no model for $tag"; exit 2; }
  fi
  echo "$tag -> $(model_of "$tag")"
done
[[ "${DRY:-0}" == 1 ]] && exit 0

cd $P/memory-r2-next
mkdir -p $OUT $DUMPS $MODELS
export HF_HOME=$SS/.hf_cache TRITON_CACHE_DIR=$SS/.triton_cache
export VLLM_CACHE_ROOT=$SS/.vllm_cache TMPDIR=/tmp/$USER.$SLURM_JOB_ID RAY_TMPDIR=/tmp/ray_$SLURM_JOB_ID
mkdir -p $TMPDIR $RAY_TMPDIR
export ANSWER_PORT=$((20000 + SLURM_JOB_ID % 20000))
echo "job $SLURM_JOB_ID on $(hostname), GPUs: $CUDA_VISIBLE_DEVICES, $(date)"
export ANSWER_GPUS=0 ANSWER_TP=1 ANSWER_GPU_UTIL=0.85 TRAIN_GPUS=1,2
export AGENT0_GPUS=1 AGENT0_TP=1 AGENT1_GPUS=1 AGENT1_TP=1
export ANSWER_MODEL_PATH=$S/aa_grpo ANSWER_MODEL=aa_grpo
export REMA_EVAL_ONLY=1 REMA_REWARD_MAX_QA_EVAL=0
export REMA_DUMP_QA=1 REMA_QA_DUMP_DIR=$DUMPS REMA_QA_DUMP_SPLITS=validation
# same as run_merge.sh
export REMA_DATE_NORMALIZE="${REMA_DATE_NORMALIZE:-1}"
export REMA_SHOW_UPDATE_DATES="${REMA_SHOW_UPDATE_DATES:-1}"
export REMA_DEDUP="${REMA_DEDUP:-1}"
export ANSWER_AGENT_MAX_PROMPT_TOKENS="${ANSWER_AGENT_MAX_PROMPT_TOKENS:-12288}"
export ANSWER_AGENT_MAX_TOKENS="${ANSWER_AGENT_MAX_TOKENS:-4096}"
PROMPT_LEN="${PROMPT_LEN:-28672}"; RESP_LEN="${RESP_LEN:-4096}"; TURNS="${TURNS:-4}"
MODEL_LEN=$((PROMPT_LEN + RESP_LEN))
source $HOME/.memory_r2_keys            # JUDGE_API_KEY, WANDB_API_KEY
export OPENAI_API_KEY="${OPENAI_API_KEY:-$JUDGE_API_KEY}"

for tag in "${TAGS[@]}"; do
  name=$(name_of "$tag"); model=$(model_of "$tag"); c=$(ckpt_of "$tag")
  if [[ -n "$c" && ! -f "$model/config.json" ]]; then
    echo "== merging $c -> $model ($(date))"
    $PY selector_pipeline/eval/convert_ckpt.py "$c" "$model"
  fi
  RUN=test_${name}_$SLURM_JOB_ID
  echo "== eval $tag: $model ($(date))"
  export REMA_EVAL_OUT=$OUT/$name.json REMA_RUN_NAME=$RUN
  export MEMORY_CACHE_DIR=$S/eval_merge/mem_$RUN/train MEMORY_CACHE_DIR_VAL=$S/eval_merge/mem_$RUN/val
  export MEMORY_CACHE_DIR_TEST=$S/eval_merge/mem_$RUN/test
  bash bash_eval.sh \
    "algorithm.switch_agent.model_paths=[$S/hf_fixed,$model]" \
    trainer.selector_stage2.train_reasoning_actor=False \
    trainer.selector_stage2.agent1_gpu_memory_utilization=0.85 \
    trainer.selector_stage2.abstract_chunks_per_session=$TURNS \
    trainer.selector_stage2.checkpoint_path=$S/eval_merge/unused_selector_$RUN.json \
    trainer.selector_stage2.metrics_path=$S/eval_merge/unused_selector_$RUN.jsonl \
    trainer.experiment_name=$RUN \
    trainer.default_local_dir=$S/eval_merge/ckpt_$RUN \
    trainer.resume_mode=disable trainer.save_freq=-1 \
    "trainer.logger=[console]" \
    data.val_files=$S/data/locomo/processed_stage2/test.parquet \
    data.val_batch_size=7 \
    data.max_prompt_length=$PROMPT_LEN \
    data.max_response_length=$RESP_LEN \
    actor_rollout_ref.rollout.max_num_turns=$TURNS \
    actor_rollout_ref.rollout.max_model_len=$MODEL_LEN \
    actor_rollout_ref.rollout.max_num_batched_tokens=$((MODEL_LEN + 1024)) \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.model.use_remove_padding=True
  echo "== judge $tag ($(date))"
  OPENAI_JUDGE_MODEL=gpt-4o-mini $PY src/testing/pipeline_test_locomo_qa_dump/score_locomo_qa_dumps.py \
    --dump_root $DUMPS/$RUN/validation/step_unknown \
    --output $OUT/${name}_judge.json --max_workers 32 || echo "judge for $tag failed (dumps kept in $DUMPS/$RUN)"
done
echo "== done $(date)"; ls -l $OUT
