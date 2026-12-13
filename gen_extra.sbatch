#!/bin/bash
#SBATCH -J extra_qa
#SBATCH -p gpu_h200
#SBATCH --gres=gpu:h200:1
#SBATCH -c 6
#SBATCH --mem=160G
#SBATCH -t 3:00:00
#SBATCH -o /nfs/roberts/project/cpsc4880/cpsc4880_hw627/memory-r2-next/logs/extra_qa_%j.out
# Extra training questions with gpt-oss-120b on 1 GPU, then the parquet splits. No training.
set -eo pipefail
P=/nfs/roberts/project/cpsc4880/cpsc4880_hw627
S=/nfs/roberts/scratch/cpsc4880/cpsc4880_hw627
cd $P/memory-r2-next
export HF_HOME=$S/.hf_cache VLLM_CACHE_ROOT=$S/.vllm_cache TMPDIR=/tmp/$USER.$SLURM_JOB_ID
mkdir -p $TMPDIR
export PYTHONHASHSEED=0
NG=$(nvidia-smi -L | wc -l)   # gpt-oss on all GPUs of the job (TP = number of GPUs)
export ANSWER_PORT=$((20000 + SLURM_JOB_ID % 20000)) ANSWER_GPUS=$(seq -s, 0 $((NG - 1))) ANSWER_TP=$NG ANSWER_GPU_UTIL=0.88
OUT=$S/memory2/data/locomo/extra_qa_build
mkdir -p $OUT
bash start_answer_server.sh
trap 'bash stop_answer_server.sh || true' EXIT
$P/envs/rema-gptoss/bin/python -u selector_pipeline/gen_extra_qa.py \
  --base-url http://127.0.0.1:$ANSWER_PORT/v1 --out-dir $OUT
$P/envs/rema/bin/python -u selector_pipeline/build_extra_data.py $OUT/locomo16_stage2_extra.json
