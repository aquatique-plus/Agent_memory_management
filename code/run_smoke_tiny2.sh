#!/bin/bash
# Smoke test for speedups A+B+C: conv-43 AND conv-47, sessions 1-4, 2 iterations, 3x H200
# (two conversations so the batched local replay, speedup C, is exercised).
#   ./run_smoke_tiny2.sh          # speedups on
#   SPEEDUP=0 ./run_smoke_tiny2.sh  # baseline: original behaviour, for timing comparison
# Own selector + memory-snapshot dirs per mode; no model checkpoint, no wandb.
S=/nfs/roberts/scratch/cpsc4880/cpsc4880_hw627/memory2
MODE=$([[ "${SPEEDUP:-1}" == 1 ]] && echo fast || echo base)
T=$S/test-outputs/smoke_tiny2_$MODE
cd /nfs/roberts/project/cpsc4880/cpsc4880_hw627/memory-r2-next
export ANSWER_GPUS=0 ANSWER_TP=1 ANSWER_GPU_UTIL=0.55 TRAIN_GPUS=0,1,2
export AGENT0_GPUS=1 AGENT0_TP=1 AGENT1_GPUS=2 AGENT1_TP=2
export MEMORY_CACHE_DIR=$S/memory_snapshots_smoke_tiny2_$MODE
if [[ "$MODE" == base ]]; then
  export REMA_REWARD_MAX_INNER_WORKERS=4 REMA_LOCAL_SESSION_QA_ONLY=0 REMA_BATCH_LOCAL_ROLLOUTS=0
fi
sbatch -J memr2_tiny2_$MODE -p gpu_h200,scavenge_gpu --gres=gpu:h200:3 \
  -c 18 --mem=360G -t 2:00:00 --requeue "$@" run_h200.sbatch \
  data.train_files=$S/data/locomo/processed_stage2_tiny2/train.parquet \
  data.val_files=$S/data/locomo/processed_stage2_tiny2/val.parquet \
  trainer.total_epochs=2 trainer.save_freq=-1 "trainer.logger=[console]" \
  trainer.experiment_name=smoke_tiny2_$MODE \
  trainer.selector_stage2.checkpoint_path=$T/selector.json \
  trainer.selector_stage2.metrics_path=$T/selector_metrics.jsonl
