#!/bin/bash
# Memory-R2 selector stage 2 on 4x H200 (same 4-GPU layout as on scorpio):
#   GPU 0,1: gpt-oss-120b answer server (TP2) + frozen fact extractor
#   GPU 2,3: memory manager (FSDP + vLLM)
# submit:        sbatch run_h200.sbatch
# smoke test:    sbatch -t 1:00:00 run_h200.sbatch trainer.total_training_steps=1 trainer.selector_stage2.total_training_steps=1
# extra args are passed to the trainer as hydra overrides.
#
# GPU layout is set by env vars (see bash.sh); --gres must match the GPUs used:
#   4 GPUs, original layout (default, no env needed):
#       sbatch run_h200.sbatch
#   3x H200: gpt-oss alone on GPU 0 (TP1), extractor on 1, memory manager on 2:
#       ANSWER_GPUS=0 ANSWER_TP=1 ANSWER_GPU_UTIL=0.85 TRAIN_GPUS=1,2 \
#       AGENT0_GPUS=1 AGENT0_TP=1 AGENT1_GPUS=1 AGENT1_TP=1 \
#       sbatch --gres=gpu:h200:3 run_h200.sbatch
#   4x H200: gpt-oss on 0, extractor on 1, memory manager (FSDP over 2 GPUs) on 2,3:
#       ANSWER_GPUS=0 ANSWER_TP=1 ANSWER_GPU_UTIL=0.85 TRAIN_GPUS=1,2,3 \
#       AGENT0_GPUS=1 AGENT0_TP=1 AGENT1_GPUS=2 AGENT1_TP=2 \
#       sbatch run_h200.sbatch
#   (agent1 GPU count must divide train_batch_size * rollout.n, so use 1, 2 or 4)
#SBATCH -J memr2
#SBATCH -p gpu_h200
#SBATCH --gres=gpu:h200:4
#SBATCH -c 24
#SBATCH --mem=480G
#SBATCH -t 2-00:00:00
#SBATCH -o /nfs/roberts/project/cpsc4880/cpsc4880_hw627/memory-r2-next/logs/slurm_%j.out
set -eo pipefail
P=/nfs/roberts/project/cpsc4880/cpsc4880_hw627
S=/nfs/roberts/scratch/cpsc4880/cpsc4880_hw627
cd $P/memory-r2-next
source $HOME/.memory_r2_keys            # JUDGE_API_KEY, WANDB_API_KEY (chmod 600)
export HF_HOME=$S/.hf_cache TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$S/.triton_cache}
export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-$S/.vllm_cache} TMPDIR=/tmp/$USER.$SLURM_JOB_ID RAY_TMPDIR=/tmp/ray_$SLURM_JOB_ID
mkdir -p $TMPDIR $RAY_TMPDIR
# GPU nodes are shared by several jobs: give the answer server a per-job port
export ANSWER_PORT=$((20000 + SLURM_JOB_ID % 20000))
echo "job $SLURM_JOB_ID on $(hostname), GPUs: $CUDA_VISIBLE_DEVICES, answer port $ANSWER_PORT, $(date)"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv
bash bash.sh "$@"
