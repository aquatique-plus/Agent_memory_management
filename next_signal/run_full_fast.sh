#!/bin/bash
# Independent full run with speedups A+B+C (bash.sh env) + D (CUDA graph) + E (remove padding).
# Runs NEXT TO the original job: every output path differs from the original run
# (checkpoints, selector, memory snapshots, wandb name, logs, answer port).
# Fresh start; resume_mode=auto resumes from its own checkpoints if resubmitted.
#   usage: ./run_full_fast.sh
S=/nfs/roberts/scratch/cpsc4880/cpsc4880_hw627/memory2
EXP=locomo_selector_stage2_fast
T=$S/test-outputs/selector_stage2_fast
cd /nfs/roberts/project/cpsc4880/cpsc4880_hw627/memory-r2-next
export ANSWER_GPUS=0 ANSWER_TP=1 ANSWER_GPU_UTIL=0.85 TRAIN_GPUS=1,2,3
export AGENT0_GPUS=1 AGENT0_TP=1 AGENT1_GPUS=2 AGENT1_TP=2
export MEMORY_CACHE_DIR=$S/memory_snapshots_full_fast
sbatch -J memr2_fast -p gpu_h200 --gres=gpu:h200:4 -c 24 --mem=480G -t 2-00:00:00 "$@" \
  run_h200.sbatch trainer.resume_mode=auto \
  trainer.experiment_name=$EXP \
  trainer.default_local_dir=$S/checkpoints/verl_examples/$EXP \
  trainer.selector_stage2.checkpoint_path=$T/selector.json \
  trainer.selector_stage2.metrics_path=$T/selector_metrics.jsonl \
  actor_rollout_ref.rollout.enforce_eager=False \
  actor_rollout_ref.rollout.free_cache_engine=False \
  actor_rollout_ref.model.use_remove_padding=True
