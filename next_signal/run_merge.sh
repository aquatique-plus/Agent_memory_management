#!/bin/bash
# Merged pipeline on 4x H200. Everything it writes is separate from the earlier runs.
#   ./run_merge.sh                 # full run, selector (V+U), 30 iterations
#   SMOKE=1 ./run_merge.sh         # 1 iteration, conv-43/47 sessions 1-4, no checkpoint, no wandb
#   SMOKE=2 ./run_merge.sh         # 1 iteration on the full data, no checkpoint, no wandb
#   DRY=1 ./run_merge.sh           # print the sbatch command, submit nothing
#   RUN=name ./run_merge.sh ...    # run name (default merge_$MODE)
#   MODE=vu|v|random               # how sessions are chosen (default vu)
#   DATA=dir                       # dataset dir under $S/data/locomo (default processed_stage2)
# Shared fixes can be switched off one by one for ablations:
#   REMA_DATE_NORMALIZE=0 REMA_SHOW_UPDATE_DATES=0 REMA_DEDUP=0
# Lengths: memory manager prompt 28672, response 4096 (paper setting), 4 chunks per session;
# answer agent prompt 12288, response 4096 including reasoning.
#   SHORT=1                        # memory manager prompt 16384, response 2048 (teammate's runs)
#   PROMPT_LEN= RESP_LEN= TURNS=   # set one by one
# Training: answer agent gpt-oss-120b, reward F1. Evaluation (aa_grpo + gpt-4o-mini) is separate.
set -eo pipefail
S=/nfs/roberts/scratch/cpsc4880/cpsc4880_hw627/memory2
MODE="${MODE:-vu}"
RUN="${RUN:-merge_$MODE}"
DATA="${DATA:-processed_stage2}"
EXTRA=()
if [[ "${SMOKE:-0}" == 1 ]]; then
  RUN="${RUN}_smoke"; DATA=processed_stage2_tiny2
  EXTRA=(trainer.total_epochs=1 trainer.save_freq=-1 "trainer.logger=[console]")
  TIME=2:00:00
elif [[ "${SMOKE:-0}" == 2 ]]; then
  # one iteration on the full data: checks the longer prompts in training too
  RUN="${RUN}_smoke_full"
  EXTRA=(trainer.total_epochs=1 trainer.save_freq=-1 "trainer.logger=[console]")
  TIME=3:00:00
fi
T=$S/test-outputs/$RUN
cd /nfs/roberts/project/cpsc4880/cpsc4880_hw627/memory-r2-next
export ANSWER_GPUS=0 ANSWER_TP=1 ANSWER_GPU_UTIL=0.85 TRAIN_GPUS=1,2,3
export AGENT0_GPUS=1 AGENT0_TP=1 AGENT1_GPUS=2 AGENT1_TP=2
export MEMORY_CACHE_DIR=$S/memory_snapshots_$RUN
export REMA_DATE_NORMALIZE="${REMA_DATE_NORMALIZE:-1}"
export REMA_SHOW_UPDATE_DATES="${REMA_SHOW_UPDATE_DATES:-1}"
export REMA_DEDUP="${REMA_DEDUP:-1}"
export REMA_KEEP_QA_SCORES=1
export REMA_QA_SCORE_LOG=$T/qa_scores.jsonl
if [[ "${SHORT:-0}" == 1 ]]; then
  PROMPT_LEN="${PROMPT_LEN:-16384}"; RESP_LEN="${RESP_LEN:-2048}"
fi
PROMPT_LEN="${PROMPT_LEN:-28672}"
RESP_LEN="${RESP_LEN:-4096}"
TURNS="${TURNS:-4}"
MODEL_LEN=$((PROMPT_LEN + RESP_LEN))
# per-GPU token budget of one actor micro batch; must hold the longest trajectory
TOKEN_BUDGET=$(( MODEL_LEN > 36864 ? MODEL_LEN : 36864 ))
export ANSWER_AGENT_MAX_PROMPT_TOKENS="${ANSWER_AGENT_MAX_PROMPT_TOKENS:-12288}"
export ANSWER_AGENT_MAX_TOKENS="${ANSWER_AGENT_MAX_TOKENS:-4096}"
CMD=(sbatch -J "memr2_$RUN" -p gpu_h200 --gres=gpu:h200:4 -c 24 --mem=480G -t "${TIME:-2-00:00:00}"
  run_h200.sbatch trainer.resume_mode=auto
  data.train_files=$S/data/locomo/$DATA/train.parquet
  data.val_files=$S/data/locomo/$DATA/val.parquet
  data.max_prompt_length=$PROMPT_LEN
  data.max_response_length=$RESP_LEN
  actor_rollout_ref.rollout.max_num_turns=$TURNS
  trainer.selector_stage2.abstract_chunks_per_session=$TURNS
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$TOKEN_BUDGET
  actor_rollout_ref.rollout.max_model_len=$MODEL_LEN
  actor_rollout_ref.rollout.max_num_batched_tokens=$((MODEL_LEN + 1024))
  trainer.experiment_name=$RUN
  trainer.default_local_dir=$S/checkpoints/verl_examples/$RUN
  trainer.selector_stage2.checkpoint_path=$T/selector.json
  trainer.selector_stage2.metrics_path=$T/selector_metrics.jsonl
  trainer.selector_stage2.reasoning_update_bonus_weight=0
  trainer.selector_stage2.allocation.enabled=true
  trainer.selector_stage2.allocation.mode=$MODE
  actor_rollout_ref.rollout.enforce_eager=False
  actor_rollout_ref.rollout.free_cache_engine=False
  actor_rollout_ref.model.use_remove_padding=False
  "${EXTRA[@]}" "$@")
if [[ "${DRY:-0}" == 1 ]]; then printf '%q ' "${CMD[@]}"; echo; exit 0; fi
mkdir -p "$T"
"${CMD[@]}"
