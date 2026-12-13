#!/bin/bash
# Full Memory-R2 selector stage-2 run on 4x H200, from scratch (no prior checkpoint).
# Layout: GPU0 gpt-oss (TP1, alone) | GPU1 fact extractor | GPU2,3 memory manager (FSDP, TP2)
# Model checkpoints every trainer.save_freq iterations -> scratch/memory2/checkpoints/...
# resume_mode=auto: if the job stops (time limit / preemption), run this script again
# and it resumes from the newest global_step_* checkpoint (memory manager + selector).
#   usage: ./run_full.sh                      # submit now
#          ./run_full.sh --dependency=afterok:<jobid>   # start after another job succeeds
cd /nfs/roberts/project/cpsc4880/cpsc4880_hw627/memory-r2-next
export ANSWER_GPUS=0 ANSWER_TP=1 ANSWER_GPU_UTIL=0.85 TRAIN_GPUS=1,2,3
export AGENT0_GPUS=1 AGENT0_TP=1 AGENT1_GPUS=2 AGENT1_TP=2
# own memory-snapshot dir (default is ./memory_snapshots, shared with any other run)
export MEMORY_CACHE_DIR=/nfs/roberts/scratch/cpsc4880/cpsc4880_hw627/memory2/memory_snapshots_full
sbatch -J memr2_full -p gpu_h200 --gres=gpu:h200:4 -c 24 --mem=480G -t 2-00:00:00 "$@" \
  run_h200.sbatch trainer.resume_mode=auto
