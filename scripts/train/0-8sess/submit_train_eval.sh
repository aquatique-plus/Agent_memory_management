#!/bin/bash
# Submit a training sbatch that sets SKIP_FINAL_TEST=1 (e.g. train_8sess_insert_surprisal.sbatch) and its
# test eval (scripts/eval_locomo.sbatch), which starts after training succeeds.
# Eval: best-on-val checkpoint, prompt 28672 / response 4096, gpt-oss-120b answer agent, gpt-4o-mini judge,
# same EXTRA_FLAGS as training; 6 turns (runs with SEGMENTS_FILE: 8, one per surprisal segment).
# Eval runs on 2x H200 for 1.5h: gpt-oss on one (TP=1), memory manager on the other. (2x H100 failed: the
# memory manager already holds ~53GB before vLLM starts, more than gpu_memory_utilization 0.5 x 80GB.)
# Usage: bash scripts/train/0-8sess/submit_train_eval.sh train_8sess_insert_surprisal.sbatch
#        bash scripts/train/0-8sess/submit_train_eval.sh --eval-only <train_job_id> <train sbatch>
# EVAL_DEPENDENCY overrides the eval dependency (default afterok:<train job>), e.g. afterok:<convert_best_ckpt job>
# when training hit the time limit and its best checkpoint was converted separately.
set -euo pipefail
DIR=$(cd "$(dirname "$0")" && pwd)
SCRIPTS=$(cd "$DIR/../.." && pwd)
EVAL_ONLY_JOB=""
if [ "$1" = "--eval-only" ]; then EVAL_ONLY_JOB=$2; shift 2; fi
TRAIN_SBATCH=$DIR/$(basename "$1")
[ -f "$TRAIN_SBATCH" ] || { echo "no $TRAIN_SBATCH"; exit 1; }

# Read the experiment settings from the training sbatch.
# REMA_* exports (reward / QA retrieval knobs, e.g. REMA_QA_RETRIEVAL) are applied to the eval too (--export=ALL).
eval "$(grep -E '^export REMA_[A-Z_]+=' "$TRAIN_SBATCH" || true)"
# REMA_EVAL_<X>=v in the training sbatch sets REMA_<X>=v for the eval only (e.g. REMA_EVAL_QA_RETRIEVAL=topic_time
# when training retrieves without the time filter).
for _v in $(compgen -v | grep '^REMA_EVAL_' || true); do export "REMA_${_v#REMA_EVAL_}=${!_v}"; done
EXTRA_FLAGS=$(sed -n 's/^export EXTRA_FLAGS="\([^"]*\)".*/\1/p' "$TRAIN_SBATCH")
EXP_TAG=$(sed -n 's/^export EXTRA_FLAGS=.* EXP_TAG=\(.*\)$/\1/p' "$TRAIN_SBATCH")
SEGMENTS_FILE=$(sed -n 's/^export MAX_NUM_TURNS=[0-9]* SEGMENTS_FILE=\(.*\)$/\1/p' "$TRAIN_SBATCH")
# Fact-token dynamic segments (trainer.dyn_seg_features): eval uses the segments saved with the evaluated step.
case "$EXTRA_FLAGS" in *dyn_seg_features=*) SEGMENTS_FILE=dyn ;; esac
EVAL_FLAGS=$(echo "$EXTRA_FLAGS" | tr ' ' '\n' | tr '\n' ' ')
EVAL_TURNS=6
[ -n "$SEGMENTS_FILE" ] && EVAL_TURNS=8

TRAIN_JOB=${EVAL_ONLY_JOB:-$(sbatch --parsable "$TRAIN_SBATCH")}
EVAL_JOB=$(sbatch --parsable --dependency="${EVAL_DEPENDENCY:-afterok:$TRAIN_JOB}" --job-name="memr2_eval_${EXP_TAG}" \
    --partition=gpu_h200 --gres=gpu:h200:2 --cpus-per-task=12 --mem=240G --time=01:30:00 \
    --export=ALL,CKPT_TRAIN_JOB="$TRAIN_JOB",RUN_TAG="test8_${EXP_TAG}_oss120b",ANSWER_AGENT_MODEL=openai/gpt-oss-120b,LLM_JUDGE=1,JUDGE_MODEL=gpt-4o-mini,MAX_NUM_TURNS="$EVAL_TURNS",SEGMENTS_FILE="$SEGMENTS_FILE",MM_PARAM_OFFLOAD=1,VLLM_GPU_MEM_UTIL=0.92,VLLM_MAX_NUM_SEQS=128,EXTRA_HYDRA_OVERRIDES="$EVAL_FLAGS" \
    "$SCRIPTS/eval_locomo.sbatch")
echo -e "$(date +%F)\t$EXP_TAG\ttrain=$TRAIN_JOB\teval=$EVAL_JOB\tturns_eval=$EVAL_TURNS\tflags=$EVAL_FLAGS"
