#!/bin/bash
# Generated from train/prep_gpt_oss.sbatch: every path is user-side (see config.sh).
#SBATCH --job-name=prep_gpt_oss
#SBATCH --partition=devel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/slurm_%x_%j.out
#
# One-time setup for the gpt-oss-120b answer agent used by train_memory.sbatch:
#   1) pull the vLLM OpenAI-server image as a .sif (the memory_r2 conda env has vLLM 0.8.5,
#      which predates gpt-oss support)
#   2) download the tiktoken vocab gpt-oss's harmony tokenizer needs
#   3) pre-download the HF weights (~65GB) so the training job doesn't stall on it
#
# Submit:  sbatch memory_budget_evtmix/scripts/prep_gpt_oss.sbatch   (once; ~6 h max, CPU only)
#
# Image: v0.11.0 is the last vllm-openai release built on CUDA 12.8; the GPU nodes run
# driver 570 (CUDA <= 12.8), so newer cu129/cu130 images are not guaranteed to work.

set -euo pipefail

source "${CODE_ROOT:?export CODE_ROOT=<repo checkout>}/memory_budget_evtmix/scripts/config.sh"
memr2_check_paths || exit 1
SCRATCH=$BIG_WORK
VLLM_IMAGE_TAG=${VLLM_IMAGE_TAG:-v0.11.0}
SIF_PATH=${SIF_PATH:-$SCRATCH/images/vllm-openai_${VLLM_IMAGE_TAG}.sif}
TIKTOKEN_DIR=$SCRATCH/tiktoken_encodings
export HF_HOME=$HF_BIG
export HF_HUB_DISABLE_XET=1   # hf-xet download workers got OOM-killed on this cluster
CONDA_ENV=$HOME/.conda/envs/memr2   # only its hf CLI is used
export HF_TOKEN="${HF_TOKEN:-}"   # gpt-oss-120b is public
[ -n "$HF_TOKEN" ] || unset HF_TOKEN

mkdir -p "$(dirname "$SIF_PATH")" "$TIKTOKEN_DIR" "$HF_HOME"

# 1) Image. Layer extraction is a small-file storm, so keep apptainer's cache/tmp on local disk.
if [ ! -f "$SIF_PATH" ]; then
    export APPTAINER_CACHEDIR=/tmp/$USER/apptainer_cache_$SLURM_JOB_ID
    export APPTAINER_TMPDIR=/tmp/$USER/apptainer_tmp_$SLURM_JOB_ID
    mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
    trap 'rm -rf "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"' EXIT
    echo "[prep] pulling docker://vllm/vllm-openai:$VLLM_IMAGE_TAG -> $SIF_PATH"
    # mksquashfs sizes its buffers from the node's RAM and CPU count, not the job's cgroup: uncapped it
    # got OOM-killed at 32G (job 31308864). build (unlike pull) passes these caps through.
    apptainer build --mksquashfs-args "-mem 4G -processors $SLURM_CPUS_PER_TASK" \
        "$SIF_PATH.partial" "docker://vllm/vllm-openai:$VLLM_IMAGE_TAG"
    mv "$SIF_PATH.partial" "$SIF_PATH"
else
    echo "[prep] image already present: $SIF_PATH"
fi
apptainer exec "$SIF_PATH" python3 -c "import vllm; print('[prep] vllm in image:', vllm.__version__)"

# 2) tiktoken vocab
for enc in o200k_base cl100k_base; do
    if [ ! -s "$TIKTOKEN_DIR/${enc}.tiktoken" ]; then
        echo "[prep] downloading tiktoken vocab: $enc"
        wget -q -O "$TIKTOKEN_DIR/${enc}.tiktoken" \
            "https://openaipublic.blob.core.windows.net/encodings/${enc}.tiktoken"
    fi
done

# 3) Weights. vLLM only loads the top-level HF safetensors; skip original/ and metal/ (~130GB).
"$CONDA_ENV/bin/hf" download openai/gpt-oss-120b --exclude "original/*" "metal/*"

echo "[prep] done"
