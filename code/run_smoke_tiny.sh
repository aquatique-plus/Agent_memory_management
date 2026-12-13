#!/bin/bash
# Tiny smoke test: conv-43 sessions 1-4 only, 2 iterations, on 3x H200.
# Memory manager on 2 GPUs (FSDP, TP2) exactly like the full run, so the
# parameter update is tested the same way (the 1-GPU smoke OOMed there).
# Layout: GPU0 gpt-oss (TP1, util 0.55) + fact extractor | GPU1,2 memory manager
# No model checkpoint, no wandb; selector + memory snapshots in their own dirs.
S=/nfs/roberts/scratch/cpsc4880/cpsc4880_hw627/memory2
T=$S/test-outputs/smoke_tiny
cd /nfs/roberts/project/cpsc4880/cpsc4880_hw627/memory-r2-next
export ANSWER_GPUS=0 ANSWER_TP=1 ANSWER_GPU_UTIL=0.55 TRAIN_GPUS=0,1,2
export AGENT0_GPUS=1 AGENT0_TP=1 AGENT1_GPUS=2 AGENT1_TP=2
export MEMORY_CACHE_DIR=$S/memory_snapshots_smoke_tiny
sbatch -J memr2_tiny -p gpu_h200,scavenge_gpu --gres=gpu:h200:3 \
  -c 18 --mem=360G -t 2:00:00 --requeue "$@" run_h200.sbatch \
  data.train_files=$S/data/locomo/processed_stage2_tiny/train.parquet \
  data.val_files=$S/data/locomo/processed_stage2_tiny/val.parquet \
  trainer.total_epochs=2 trainer.save_freq=-1 "trainer.logger=[console]" \
  trainer.experiment_name=smoke_tiny \
  trainer.selector_stage2.checkpoint_path=$T/selector.json \
  trainer.selector_stage2.metrics_path=$T/selector_metrics.jsonl
