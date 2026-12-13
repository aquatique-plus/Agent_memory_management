#!/bin/bash
# Next experiment (see NEXT_EXPERIMENT.md), same pipeline as run_merge.sh except:
#   8 global pathways (was 4; teammate setting) and 8 rerolled sessions per conversation (was 4):
#     rerolled trajectories are 1/5 of all trained session trajectories (8x4 vs 8x16)
#   training data with extra questions (processed_stage2_extra); val/test unchanged
#   entropy_coeff 0.005 (was 0.001); checkpoint every 5 iterations, weights of 5, 10, ... kept
#   mode lp: learning progress + exploration bonus + fading U (selector_pipeline/allocation.py)
#   MODE=random CHECK=8 ./run_next.sh   # first: random, 8 iterations, then check_reroll.py
#   MODE=lp ./run_next.sh / MODE=random ./run_next.sh   # the comparison, 30 iterations
#   DRY=1 ./run_next.sh            # print the sbatch command, submit nothing
#   RUN=name                       # run name (default next_$MODE, next_check_$MODE with CHECK)
#   DATA=dir                       # dataset dir under $S/data/locomo (default processed_stage2_extra)
#   GLOBAL_N= SESSIONS= ENTROPY=   # 8, 8, 0.005
# Shared fixes can be switched off one by one for ablations:
#   REMA_DATE_NORMALIZE=0 REMA_SHOW_UPDATE_DATES=0 REMA_DEDUP=0
# Lengths: memory manager prompt 28672, response 4096 (paper setting), 4 chunks per session;
# answer agent prompt 12288, response 4096 including reasoning.
#   SHORT=1                        # memory manager prompt 16384, response 2048 (teammate's runs)
#   PROMPT_LEN= RESP_LEN= TURNS=   # set one by one
# Training: answer agent gpt-oss-120b, reward F1. Evaluation (aa_grpo + gpt-4o-mini) is separate.
set -eo pipefail
S=/nfs/roberts/scratch/cpsc4880/cpsc4880_hw627/memory2
MODE="${MODE:-lp}"
if [[ -n "${CHECK:-}" ]]; then RUN="${RUN:-next_check_$MODE}"; else RUN="${RUN:-next_$MODE}"; fi
DATA="${DATA:-processed_stage2_extra}"
GLOBAL_N="${GLOBAL_N:-8}"; SESSIONS="${SESSIONS:-8}"; ENTROPY="${ENTROPY:-0.005}"
EXTRA=()
if [[ -n "${CHECK:-}" ]]; then EXTRA=(trainer.total_epochs=$CHECK); TIME=1-00:00:00; fi
# HOME_OUT=1: everything the run writes goes to $HOME/memr2_tests (own quota; scratch is shared and
# can fill up). No checkpoints, no wandb: for tests that only need the metrics.
DATA_ROOT=$S/data/locomo
if [[ "${HOME_OUT:-0}" == 1 ]]; then
  OUTROOT=$HOME/memr2_tests
  DATA_ROOT=$OUTROOT/data
  export VLLM_CACHE_ROOT=$OUTROOT/cache/vllm TRITON_CACHE_DIR=$OUTROOT/cache/triton
  mkdir -p $VLLM_CACHE_ROOT $TRITON_CACHE_DIR
fi
[[ -f $DATA_ROOT/$DATA/train.parquet ]] || { echo "missing $DATA_ROOT/$DATA (run gen_extra.sbatch first)"; exit 1; }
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
[[ "${HOME_OUT:-0}" == 1 ]] && T=$OUTROOT/test-outputs/$RUN
cd /nfs/roberts/project/cpsc4880/cpsc4880_hw627/memory-r2-next
export REMA_MILESTONE_EVERY=5
export ANSWER_GPUS=0 ANSWER_TP=1 ANSWER_GPU_UTIL=0.85 TRAIN_GPUS=1,2,3
export AGENT0_GPUS=1 AGENT0_TP=1 AGENT1_GPUS=2 AGENT1_TP=2
# GPUS=3: memory manager on one GPU (FSDP over 1, states offloaded to CPU as in the config)
SBATCH_RES=(-p gpu_h200 --gres=gpu:h200:4 -c 24 --mem=480G)
LAYOUT_EXTRA=()
HOME_EXTRA=()
[[ "${HOME_OUT:-0}" == 1 ]] && HOME_EXTRA=(trainer.save_freq=-1 "trainer.logger=[console]")
if [[ "${GPUS:-4}" == 3 ]]; then
  export TRAIN_GPUS=1,2 AGENT1_GPUS=1 AGENT1_TP=1
  SBATCH_RES=(-p gpu_h200 --gres=gpu:h200:3 -c 18 --mem="${MEM:-150G}")
elif [[ "${GPUS:-4}" == 2 ]]; then
  # gpu_devel (2 GPUs, 6 h): gpt-oss + frozen extractor share GPU 0 (as in the original layout),
  # memory manager alone on GPU 1; its vLLM KV cache is freed during the update. No checkpoints.
  export ANSWER_GPU_UTIL=0.56 TRAIN_GPUS=0,1 AGENT0_GPUS=1 AGENT0_TP=1 AGENT1_GPUS=1 AGENT1_TP=1
  SBATCH_RES=(-p gpu_devel --gres=gpu:h200:2 -c "${CPUS:-6}" --mem=250G)
  TIME=6:00:00
  LAYOUT_EXTRA=(actor_rollout_ref.rollout.free_cache_engine=True actor_rollout_ref.rollout.enforce_eager=True trainer.save_freq=-1)
fi
export MEMORY_CACHE_DIR=$S/memory_snapshots_$RUN
[[ "${HOME_OUT:-0}" == 1 ]] && export MEMORY_CACHE_DIR=$OUTROOT/memory_snapshots_$RUN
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
CMD=(sbatch -J "memr2_$RUN" "${SBATCH_RES[@]}" -t "${TIME:-2-00:00:00}"
  run_h200.sbatch trainer.resume_mode=auto
  data.train_files=$DATA_ROOT/$DATA/train.parquet
  data.val_files=$DATA_ROOT/$DATA/val.parquet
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
  trainer.selector_stage2.allocation.sessions_per_conversation=$SESSIONS
  actor_rollout_ref.rollout.n=$GLOBAL_N
  actor_rollout_ref.actor.entropy_coeff=$ENTROPY
  trainer.save_freq=5
  actor_rollout_ref.rollout.enforce_eager=False
  actor_rollout_ref.rollout.free_cache_engine=False
  actor_rollout_ref.model.use_remove_padding=False
  "${LAYOUT_EXTRA[@]}" "${EXTRA[@]}" "${HOME_EXTRA[@]}" "$@")
if [[ "${DRY:-0}" == 1 ]]; then printf '%q ' "${CMD[@]}"; echo; exit 0; fi
mkdir -p "$T"
# U labels depend only on the dialogue: reuse the ones of merge_vu (checked against the sessions at start)
[[ -f $T/u_labels.json ]] || cp $S/test-outputs/merge_vu/u_labels.json $T/u_labels.json
"${CMD[@]}"
