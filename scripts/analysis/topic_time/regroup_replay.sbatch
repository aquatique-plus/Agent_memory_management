#!/bin/bash
#SBATCH --job-name=memr2_regroup
#SBATCH --partition=gpu_h200
#SBATCH --qos=normal
#SBATCH --gres=gpu:h200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=120G
#SBATCH --time=01:00:00
#SBATCH --output=/nfs/roberts/scratch/pi_qc88/wf287/memory_r2/logs/slurm_%x_%j.out
# Re-ask test of regroup_replay.py on the B10 topicfact_ftrew_bgprev_guard step10 test banks
# (default base,grpx; others: noact grp_noact grpsem_noact grpx_noact): gpt-oss-120b answer agent on 1 H200, then gpt-4o-mini judge, then paired tables.
set -uo pipefail
REPO=/nfs/roberts/project/pi_qc88/wf287/memory_r2
SCRATCH=/nfs/roberts/scratch/pi_qc88/wf287/memory_r2
PY=/nfs/roberts/project/pi_qc88/wf287/conda-envs/memory_r2/bin/python
RUN=b10
VARIANTS=${VARIANTS:-base,grpx}
BANK_RUN=${BANK_RUN:-test8_insertonly_topicfact_ftrew_bgprev_guard_oss120b_20261202_235146}   # eval run whose banks are re-read
echo "[regroup] bank run=$BANK_RUN variants=$VARIANTS"
OUT=$SCRATCH/qa_dumps/regroup_${SLURM_JOB_ID}
PORT=$((20000 + SLURM_JOB_ID % 10000))

CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} VLLM_JUDGE_MODEL=openai/gpt-oss-120b VLLM_TENSOR_PARALLEL=1 \
    VLLM_BASE_PORT=$PORT SERVER_LOG_DIR=$SCRATCH/logs/answer_agent_$SLURM_JOB_ID \
    bash $REPO/scripts/train/vllm_server_gpt_oss.sh > $SCRATCH/logs/answer_agent_$SLURM_JOB_ID.log 2>&1 &
AA_PID=$!
trap 'pkill -P $AA_PID 2>/dev/null; kill $AA_PID 2>/dev/null' EXIT
URL=http://$(hostname):$PORT/v1
for i in $(seq 1 180); do curl -sf $URL/models >/dev/null 2>&1 && break; sleep 10; done
curl -sf $URL/models >/dev/null || { echo "[regroup] answer agent did not come up"; exit 1; }
echo "[regroup] answer agent up at $URL"

set -a; source $REPO/src/.env 2>/dev/null || true; set +a
export JUDGE_PROVIDER=openai JUDGE_BASE_URLS=$URL JUDGE_API_KEY=EMPTY OPENAI_JUDGE_MODEL=openai/gpt-oss-120b
export ANSWER_AGENT_MAX_TOKENS=4096 ANSWER_AGENT_MAX_PROMPT_TOKENS=12288     # same caps as eval_locomo.sbatch
export OPENAI_CACHE_DIR=$OUT/aa_cache; mkdir -p $OPENAI_CACHE_DIR          # fresh cache: no reuse of old answers
export EMBEDDING_CACHE_DIR=$SCRATCH/workspace/embedding_cache
$PY $REPO/scripts/analysis/topic_time/regroup_replay.py --out $OUT --variants $VARIANTS --run $BANK_RUN || exit 1

export LLM_JUDGE_MODEL=gpt-4o-mini LLM_JUDGE_PROVIDER=openai
for v in ${VARIANTS//,/ }; do
    $PY $REPO/src/testing/pipeline_test_locomo_qa_dump/score_locomo_qa_dumps.py \
        --dump_root $OUT/$v/test/step_unknown --output $OUT/score_$v.json --llm_judge --judge_provider openai
done
$PY $REPO/scripts/analysis/topic_time/regroup_replay.py --out $OUT --variants $VARIANTS --run $BANK_RUN --summarize | tee $OUT/summary.txt
echo "[regroup] done -> $OUT"
