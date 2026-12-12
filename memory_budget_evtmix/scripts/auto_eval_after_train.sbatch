#!/bin/bash
#SBATCH --job-name=memr2_autoeval
#SBATCH --partition=day --nodes=1 --ntasks=1 --cpus-per-task=1 --mem=2G --time=00:20:00
#SBATCH --output=logs/slurm_%x_%j.out
#
# Chained evaluation of one training arm (submit with --dependency=afterok:<train job>).
#   STAGE=1 (default): find the step-10 hf_fixed checkpoint of TRAIN_JOB / TAG, submit
#       E2 (eval_locomo.sbatch, our 7B answer agent + gpt-4o-mini judge) and OOD (eval_ood/run_eval.sbatch, MSC +
#       MemBench), then this script again as STAGE=2 after E2.
#   STAGE=2: submit the gpt-oss-120b answer-agent eval (budget_eval.sbatch, default top-30, PREFIX=OSS) on the E2 dump.
# The arm's memory flags (REMA_FACT_STYLE, REMA_CONSOLIDATE*, REMA_DATE_NORM, REMA_CAPTION_INJECT, ...) must be in
# the submitting environment (--export=ALL); the FACT_FIX flags are set here, as train_arm.sbatch does.
#   TAG=EVT TRAIN_JOB=35018606 sbatch --dependency=afterok:35018606 --export=ALL auto_eval_after_train.sbatch
#   CK_OVERRIDE=<hf dir> TAG=S1 sbatch --export=ALL auto_eval_after_train.sbatch   (any hf checkpoint, e.g. a weight average)
set -uo pipefail
: "${TAG:?set TAG}"; [ -n "${CK_OVERRIDE:-}" ] || : "${TRAIN_JOB:?set TRAIN_JOB or CK_OVERRIDE}"; TRAIN_JOB=${TRAIN_JOB:-none}
MINE=${CODE_ROOT:?export CODE_ROOT=<repo checkout>}/memory_budget_evtmix/scripts
source "$MINE/config.sh"
export REMA_FACT_SESSION_TIME=1 REMA_FACT_CONTEXT_TURNS=3 REMA_FACT_PROMPT=v2 REMA_EXEC_PROMPT=v2
export REMA_FACT_TIME_MODE=${REMA_FACT_TIME_MODE:-both}
STAGE=${STAGE:-1}
echo "[autoeval] TAG=$TAG TRAIN_JOB=$TRAIN_JOB STAGE=$STAGE style=${REMA_FACT_STYLE:-} consolidate=${REMA_CONSOLIDATE:-0}/${REMA_CONSOLIDATE_MODE:-jaccard} date_norm=${REMA_DATE_NORM:-0} captions=${REMA_CAPTION_INJECT:-0}"

if [ "$STAGE" = 1 ]; then
    CK=${CK_OVERRIDE:-}; [ -n "$CK" ] || CK=$(ls -d "$BIG_WORK"/checkpoints/curr_8sess_${TRAIN_JOB}_*_joint_${TAG}/global_step_10/hf_fixed 2>/dev/null | head -1)
    [ -n "$CK" ] && [ -f "$CK/config.json" ] || { echo "[autoeval] ERROR: no step-10 hf_fixed for $TAG ($TRAIN_JOB)"; exit 1; }
    echo "[autoeval] checkpoint $CK"
    E2=$(MODEL_PATH_OVERRIDE=$CK RUN_TAG=E2_${TAG}_step10 LLM_JUDGE=1 LLM_JUDGE_PROVIDER=openai \
         sbatch --parsable -J memr2_eval_${TAG} --export=ALL "$MINE/eval_locomo.sbatch")
    echo "[autoeval] E2 job $E2"
    OOD=$(RUN=E MEM_MODEL_OVERRIDE=$CK TAG=E_${TAG}_step10_v2 OOD_EMB_CACHE=$BIG_WORK/ood_cache/emb_cache \
          sbatch --parsable -J memr2_ood_${TAG} --export=ALL $CODE_ROOT/memory_budget_evtmix/ood_eval/run_eval.sbatch)
    echo "[autoeval] OOD job $OOD"
    S2=$(STAGE=2 sbatch --parsable -J memr2_autoeval2_${TAG} --dependency=afterok:$E2 --export=ALL "$MINE/auto_eval_after_train.sbatch")
    echo "[autoeval] stage-2 job $S2"
else
    RUN=$(cd "$SMALL_WORK/qa_dumps" && ls -d E2_${TAG}_step10_2* 2>/dev/null | sort | tail -1)
    [ -n "$RUN" ] || { echo "[autoeval] ERROR: no qa_dumps/E2_${TAG}_step10_*"; exit 1; }
    OSS=$(RUNS=$RUN BUDGETS=0 PREFIX=OSS ANSWER=gptoss sbatch --parsable -J memr2_oss_${TAG} --export=ALL "$MINE/budget_eval.sbatch")
    echo "[autoeval] gpt-oss eval job $OSS on $RUN"
fi
