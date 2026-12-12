#!/bin/bash
#SBATCH --job-name=memr2_probes
#SBATCH --partition=gpu_h200 --time=01:00:00
#SBATCH --nodes=1 --ntasks=1 --gres=gpu:h200:1 --cpus-per-task=6 --mem=96G
#SBATCH --output=logs/slurm_%x_%j.out
#
# Frame 3: synthetic reconstruction probes from raw LoCoMo turns (Qwen2.5-7B-Instruct, local, no external API).
# Output: memr2_runs/probes/locomo_probes_qwen7b.json (all 10 convs; training reads conv-43/conv-47).
#   MODE=date: "When did X ...?" probes with dates resolved from the session date, merged into the detail
#   probes -> memr2_runs/probes/locomo_probes_qwen7b_plusdate.json
#   MODE=relation: connection probes merged into the plusdate file -> locomo_probes_qwen7b_plusdate_rel.json
set -euo pipefail
source "${CODE_ROOT:?export CODE_ROOT=<repo checkout>}/memory_budget_evtmix/scripts/config.sh"
memr2_check_paths
memr2_activate
export HF_HOME=$MEMR2_ROOT/hf_home HF_HUB_OFFLINE=1 VLLM_CACHE_ROOT=/tmp/$USER/probes_$SLURM_JOB_ID/vllm
MODE=${MODE:-detail}
if [ "$MODE" = relation ]; then
    # relation probes (why / while / whose / reply-to / photo-in-context), merged into detail+date probes
    OUT=$SMALL_WORK/probes/locomo_probes_qwen7b_plusdate_rel.json
    EXTRA=(--mode relation --merge_with "$SMALL_WORK/probes/locomo_probes_qwen7b_plusdate.json")
elif [ "$MODE" = date ]; then
    OUT=$SMALL_WORK/probes/locomo_probes_qwen7b_plusdate.json
    EXTRA=(--mode date --merge_with "$SMALL_WORK/probes/locomo_probes_qwen7b.json")
else
    OUT=$SMALL_WORK/probes/locomo_probes_qwen7b.json; EXTRA=()
fi
mkdir -p "$(dirname "$OUT")"
python -I "$SMALL_WORK/tools/gen_probes.py" --model "$QWEN7B" \
    --convs conv-26,conv-30,conv-41,conv-42,conv-43,conv-44,conv-47,conv-48,conv-49,conv-50 --out "$OUT" "${EXTRA[@]}"
