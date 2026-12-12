#!/bin/bash
#SBATCH --job-name=memr2_ood
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a5000:1   # full runs A/B/C on RTX 5000 Ada produced garbage under load; D on A5000 was fine
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
#
# One OOD run = one memory-construction model, on MSC and/or MemBench:
#   1) serve the memory model, build memory (add)   2) serve our 7B answer agent, answer (search)
#   3) score F1 / B1 / J (gpt-4o-mini) + memory size
# The answer agent, judge, data and top_k are the same for every run.
#
#   RUN      A | B | C | D | E    (see table below; E = MEM_MODEL_OVERRIDE, all ops)
#   BENCH    msc | membench | both (default both)
#   LIMIT    0 = full; else MSC first N items, MemBench first N items per category
#   TAG      output folder name (default ${RUN}_full or ${RUN}_smallN)
#
#   sbatch --export=ALL,RUN=C,LIMIT=5 run_eval.sbatch

set -eo pipefail
ROOT=${MEMR2_ROOT:?export MEMR2_ROOT=<work dir>}
EVAL=${EVAL_DIR:-$ROOT/eval_ood}   # runs/, logs/, cache/
CKPT=$ROOT/checkpoints

RUN=${RUN:?set RUN=A|B|C|D}
BENCH=${BENCH:-both}
LIMIT=${LIMIT:-0}
WORKERS=${WORKERS:-32}
TAG=${TAG:-${RUN}_$([ "$LIMIT" = 0 ] && echo full || echo small$LIMIT)}

case "$RUN" in
    A) MEM_MODEL=Qwen/Qwen2.5-7B-Instruct;              INSERT_ONLY=0 ;;       # base
    B) MEM_MODEL=ahmedehabb/Memory-R2;                  INSERT_ONLY=0 ;;       # official Memory-R2
    C) MEM_MODEL=$CKPT/memory_8sess_insertonly_step10;  INSERT_ONLY=bypass ;;  # ours, as trained
    D) MEM_MODEL=$CKPT/memory_8sess_insertonly_step10;  INSERT_ONLY=0 ;;       # ours, all ops
    E) MEM_MODEL=${MEM_MODEL_OVERRIDE:?RUN=E needs MEM_MODEL_OVERRIDE=<hf_fixed dir>}
       INSERT_ONLY=0 ;;                                                        # any joint-trained ckpt, all ops
    *) echo "unknown RUN=$RUN"; exit 1 ;;
esac
export REMA_INSERT_ONLY=$INSERT_ONLY
ANSWER_MODEL=$CKPT/answer_agent_aa_grpo_bf16

[ "$BENCH" = both ] && BENCHES="msc membench" || BENCHES=$BENCH
OUT=$EVAL/runs/$TAG
mkdir -p "$EVAL/logs"; for b in $BENCHES; do mkdir -p "$OUT/$b"; done

set +u
module reset >/dev/null 2>&1
module load miniconda/24.11.3
eval "$(conda shell.bash hook)"
conda activate memr2
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

export HF_HOME=$ROOT/hf_home HF_HUB_OFFLINE=1
export EMBEDDING_CACHE_DIR=${OOD_EMB_CACHE:-$EVAL/emb_cache}   # set OOD_EMB_CACHE to a scratch dir: the cache is ~450k files (home inode quota is 500k)
# Key file holds either a bare key or OPENAI_API_KEY=<key>; never echoed.
KEY_FILE=${KEY_FILE:-$ROOT/GPT_API_Key.txt}
OPENAI_API_KEY=$(grep -oE 'sk-[A-Za-z0-9_-]+' "$KEY_FILE" | head -1)
export OPENAI_API_KEY
: "${OPENAI_API_KEY:?no sk-... key found in $KEY_FILE}"
export PYTHONUNBUFFERED=1
# Private, node-local vLLM/torch.compile cache: the shared ~/.cache/vllm was written by concurrent jobs
export VLLM_CACHE_ROOT=/tmp/vllm_cache_$SLURM_JOB_ID
MAX_ZERO_FRAC=${MAX_ZERO_FRAC:-0.2}   # abort if more than this share of items ends up with 0 memories

BASE_PORT=$((20000 + (SLURM_JOB_ID % 10000) * 2))
MAX_FAIL=${MAX_FAIL:-$([ "$LIMIT" = 0 ] && echo 50 || echo 0)}   # LLM call failures tolerated per bench
echo "[run] job=$SLURM_JOB_ID node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "[run] RUN=$RUN TAG=$TAG BENCHES=$BENCHES LIMIT=$LIMIT mem_model=$MEM_MODEL REMA_INSERT_ONLY=$REMA_INSERT_ONLY"

start_server() {   # $1 model path/id, $2 served name, $3 log, $4 port
    PORT=$4; URL=http://127.0.0.1:$PORT/v1/chat/completions
    setsid python -m vllm.entrypoints.openai.api_server --model "$1" --served-model-name "$2" \
        --host 127.0.0.1 --port $PORT --dtype bfloat16 --max-model-len 16384 \
        --gpu-memory-utilization 0.90 --max-num-seqs 64 --enforce-eager --disable-log-requests > "$3" 2>&1 &
    SERVER_PID=$!
    for i in $(seq 1 180); do
        curl -sf http://127.0.0.1:$PORT/v1/models >/dev/null && { echo "[run] server up: $2"; return 0; }
        kill -0 $SERVER_PID 2>/dev/null || { echo "[run] server died, see $3"; tail -30 "$3"; exit 1; }
        sleep 5
    done
    echo "[run] server timeout"; exit 1
}
stop_server() {   # kill the whole process group (API server + engine workers)
    [ -n "${SERVER_PID:-}" ] || return 0
    kill -- -$SERVER_PID 2>/dev/null || true; wait $SERVER_PID 2>/dev/null || true
    for i in $(seq 1 30); do pgrep -g $SERVER_PID >/dev/null || break; sleep 2; done
    pkill -9 -g $SERVER_PID 2>/dev/null || true; SERVER_PID=""
}
trap stop_server EXIT

# 1) build memory
start_server "$MEM_MODEL" memory_model "$OUT/vllm_memory.log" $BASE_PORT
for b in $BENCHES; do
    python $EVAL/ood_driver.py --bench $b --phase add --store "$OUT/$b/memory_store" \
        --mem_url $URL --mem_model memory_model --limit $LIMIT --workers $WORKERS \
        2>&1 | grep -v "it/s\]$" | tee "$OUT/$b/add.log" | grep -E "^\[driver\]|failed|Error|Traceback" || true
    NFAIL=$(grep -c 'LLM call failed' "$OUT/$b/add.log" || true)
    echo "[run] $b add: LLM call failures = $NFAIL, memories = $(grep -oE 'Saved [0-9]+' "$OUT/$b/add.log" | awk '{s+=$2} END {print s+0}')"
    [ "$NFAIL" -le "$MAX_FAIL" ] || { echo "[run] ABORT: too many LLM failures on $b add"; grep -iE 'Error|exception' "$OUT/vllm_memory.log" | sort | uniq -c | sort -rn | head -5; exit 1; }
    read NZERO NITEMS < <(grep -oE 'Saved [0-9]+ memories for' "$OUT/$b/add.log" | awk '{t++; if ($2==0) z++} END {print z+0, t+0}')
    echo "[run] $b add: items with 0 memories = $NZERO / $NITEMS"
    awk -v z=$NZERO -v n=$NITEMS -v f=$MAX_ZERO_FRAC 'BEGIN {exit !(n > 0 && z <= f * n)}' || \
        { echo "[run] ABORT: too many empty memory stores on $b"; grep -m3 'unparseable reply' "$OUT/$b/add.log" | cut -c1-600; exit 1; }
done
stop_server

# 2) answer with our 7B answer agent
start_server "$ANSWER_MODEL" answer_agent "$OUT/vllm_answer.log" $((BASE_PORT + 1))
for b in $BENCHES; do
    python $EVAL/ood_driver.py --bench $b --phase search --store "$OUT/$b/memory_store" \
        --answer_url $URL --answer_model answer_agent --out "$OUT/$b/results.json" \
        --limit $LIMIT --workers $WORKERS 2>&1 | tee "$OUT/$b/search.log" | grep -E "^\[driver\]|failed|Traceback" || true
done
stop_server

# 3) score
for b in $BENCHES; do
    python $EVAL/score.py --results "$OUT/$b/results.json" --store "$OUT/$b/memory_store" \
        --out "$OUT/$b/scored.json" > "$OUT/$b/score.log" 2>&1 && \
        python -c "import json,sys; s=json.load(open(sys.argv[1]))['summary']; print('[run] $b', json.dumps({k: {m: round(v[m],4) for m in ('n','acc','f1','b1','j') if m in v} for k, v in s.items() if k!='memory'}), 'memory', s['memory'])" "$OUT/$b/scored.json" \
        || { echo "[run] scoring failed for $b"; tail -20 "$OUT/$b/score.log"; }
done
echo "=== RUN DONE: $OUT ==="
