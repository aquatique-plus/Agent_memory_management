#!/bin/bash
#SBATCH --job-name=memr2_convert
#SBATCH --partition=day
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=120G
#SBATCH --time=00:30:00
#SBATCH --output=/home/wf287/scratch_pi_qc88/wf287/memory_r2/logs/slurm_%x_%j.out
#
# FSDP -> HF conversion of a training run's best-on-val checkpoint, for runs that hit the time limit
# before train_memory_run.sh converted it (eval_locomo.sbatch needs global_step_<best>/hf_fixed).
# CPU only: loads the FSDP shards and writes safetensors (flash-attn init falls back without a GPU).
# Submit: CKPT_TRAIN_JOB=<train job id> sbatch scripts/train/convert_best_ckpt.sbatch
# Overrides (env): BEST_STEP (default: best_checkpoint_info.txt), N_POLICY_GPUS (FSDP world size, default 2).

set -euo pipefail
SCRATCH=/home/wf287/scratch_pi_qc88/wf287/memory_r2
REPO=/home/wf287/project_pi_qc88/wf287/memory_r2/src
CONDA_ENV=/home/wf287/project_pi_qc88/wf287/conda-envs/memory_r2
N_POLICY_GPUS=${N_POLICY_GPUS:-2}

CKPT_EXP_DIR=$(ls -d "$SCRATCH"/checkpoints/curr_*_"${CKPT_TRAIN_JOB:?set CKPT_TRAIN_JOB}"_* | head -1)
BEST_STEP=${BEST_STEP:-$(cat "$CKPT_EXP_DIR/best_checkpoint_info.txt")}
SHARDED_PATH=$CKPT_EXP_DIR/global_step_${BEST_STEP}/actor
OUT=$CKPT_EXP_DIR/global_step_${BEST_STEP}/hf_fixed
echo "[convert] $SHARDED_PATH -> $OUT"
if [ -f "$OUT/config.json" ]; then echo "[convert] already converted"; exit 0; fi

cd "$REPO"
"$CONDA_ENV/bin/python" convert_fsdp_to_hf.py \
    --fsdp_checkpoint_path "$SHARDED_PATH" \
    --huggingface_model_path "$SHARDED_PATH/huggingface" \
    --output_path "$OUT" \
    --world_size "$N_POLICY_GPUS"
# eval_locomo.sbatch checks this file before loading the model.
[ -f "$OUT/config.json" ] || { echo "[convert] ERROR: no $OUT/config.json"; exit 1; }
echo "[convert] done"
