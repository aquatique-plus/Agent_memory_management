#!/bin/bash
#SBATCH --job-name=memr2_8s_arm
#SBATCH --output=logs/slurm_%x_%j.out
#SBATCH --partition=gpu_h200 --time=10:00:00
#SBATCH --nodes=1 --ntasks=1 --gres=gpu:h200:2 --cpus-per-task=12 --mem=440G
#
# 8-session joint training (all ops), user-side paths only (config.sh). One launcher for every arm of the
# α/λ study and the EVT-mix write-in arms: the team's 8-session joint setup except for the knobs below.
# Paper mapping and results: memory_budget_evtmix/README.md
#
#   ALPHA        compression threshold α (REMA_REWARD_COMPRESSION_THRESHOLD_FRAC)     required
#   LAMBDA       compression penalty λ                                                  required
#   TAG          run label (job name memr2_8s_<TAG>, run name ..._joint_<TAG>)          required
#   WARMUP       λ = 0 for training steps 1..WARMUP, then LAMBDA                        default 0
#   UPD_BONUS / DEL_BONUS  reward bonus × share of UPDATE / DELETE ops per session (capped +0.1)  default 0
#   FACT_FIX=1   fact-extraction fixes: session date + 3 context turns in the extractor input, v2 extractor
#                and executor prompts (src/prompt/math/fact_prompts_v2.py)                         default 0
#   TIME_MODE    relative | absolute | both: how v2 facts store time (needs FACT_FIX=1)              default both
#   FID_BETA     weight of the answer-retention fidelity reward per session (frames 2/3)           default 0
#   FID_SOURCE   gold (LoCoMo QA evidence, frame 2) | probe (synthetic probes, frame 3)             default gold
#   PROBE_FILE   probes JSON for FID_SOURCE=probe (memr2_runs/probes/locomo_probes_qwen7b.json)
#                FID_SOURCE may list several sources, e.g. gold,probe (averaged per session)
#   FID_NORM=1   scale the fidelity bonus by min(1, α·dialogue / memory) (only in-budget retention pays) default 0
#   SEED         data seed                                                                          default 2843377488
#   ROLLOUT_SEED vLLM rollout sampling seed (+actor_rollout_ref.rollout.seed)                        default unset = 0
#
# Submit from Agent_memory_management-8sess/, e.g.
#   sbatch -J memr2_8s_N1 --export=ALL,ALPHA=0.25,LAMBDA=1.0,TAG=N1 memory_budget_evtmix/scripts/train_arm.sbatch
# After training, the job tests the best-validation step AND step 10 (32 sessions, 7 test convs).

: "${ALPHA:?set ALPHA}" "${LAMBDA:?set LAMBDA}" "${TAG:?set TAG}"
export STAGES_OVERRIDE=8 NUM_EPOCHS=10 DATA_SEED=${SEED:-2843377488} COMPRESSION_PENALTY=$LAMBDA
export REMA_REWARD_COMPRESSION_THRESHOLD_FRAC=$ALPHA
export COMP_WARMUP_STEPS=${WARMUP:-0}
export UPDATE_BONUS=${UPD_BONUS:-0} DELETE_BONUS=${DEL_BONUS:-0}
if [ "${FACT_FIX:-0}" = "1" ]; then
    export REMA_FACT_SESSION_TIME=1 REMA_FACT_CONTEXT_TURNS=3 REMA_FACT_PROMPT=v2 REMA_EXEC_PROMPT=v2
    export REMA_FACT_TIME_MODE=${TIME_MODE:-both}
fi
export REMA_FIDELITY_BETA=${FID_BETA:-0} REMA_FIDELITY_SOURCE=${FID_SOURCE:-gold} REMA_PROBE_FILE=${PROBE_FILE:-}
export REMA_FIDELITY_BUDGET_NORM=${FID_NORM:-0}
if [[ ",${REMA_FIDELITY_SOURCE}," == *",probe,"* ]] && [ ! -s "${REMA_PROBE_FILE}" ]; then
    echo "[$TAG] ERROR: FID_SOURCE=probe needs PROBE_FILE (got '${REMA_PROBE_FILE}')"; exit 1
fi
export EXP_TAG=joint_$TAG
export EXTRA_FLAGS=""   # joint training (all ops): never inherit insert_only from the submitting shell

# Layout from train_memory_h200x2_timeshare.sbatch: policy and gpt-oss-120b time-share both H200s.
ANSWER_AGENT_TIMESHARE=1
SERVER_GPUS=2
VLLM_TENSOR_PARALLEL=1
export REMA_REWARD_MAX_OUTER_WORKERS=${REMA_REWARD_MAX_OUTER_WORKERS:-16}
export REMA_REWARD_MAX_INNER_WORKERS=${REMA_REWARD_MAX_INNER_WORKERS:-8}
N_POLICY_GPUS=2
POLICY_EXTRA_FLAGS="actor_rollout_ref.actor.fsdp_config.param_offload=True \
actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
actor_rollout_ref.ref.fsdp_config.param_offload=True"
# ROLLOUT_SEED: vLLM sampling seed (vllm_rollout_spmd reads rollout.seed, default 0 = every run before 2026-11-28).
# Changing it replicates a run with the same data order (SEED) but different rollout samples.
[ -n "${ROLLOUT_SEED:-}" ] && POLICY_EXTRA_FLAGS="$POLICY_EXTRA_FLAGS +actor_rollout_ref.rollout.seed=$ROLLOUT_SEED"

MINE=${CODE_ROOT:?export CODE_ROOT=<repo checkout>}/memory_budget_evtmix/scripts
if grep -hE 'REMA_REWARD_COMPRESSION_THRESHOLD_FRAC=[0-9.]' "$MINE"/*.sh 2>/dev/null | grep -q .; then
    echo "[$TAG] ERROR: α is hard-coded in $MINE/*.sh"; exit 1
fi
echo "[$TAG] ALPHA=$REMA_REWARD_COMPRESSION_THRESHOLD_FRAC LAMBDA=$COMPRESSION_PENALTY WARMUP=$COMP_WARMUP_STEPS UPDATE_BONUS=$UPDATE_BONUS DELETE_BONUS=$DELETE_BONUS"
echo "[$TAG] FACT_FIX=${FACT_FIX:-0} TIME_MODE=${REMA_FACT_TIME_MODE:-} FID_BETA=$REMA_FIDELITY_BETA FID_SOURCE=$REMA_FIDELITY_SOURCE FID_NORM=$REMA_FIDELITY_BUDGET_NORM PROBE_FILE=$REMA_PROBE_FILE SEED=$DATA_SEED ROLLOUT_SEED=${ROLLOUT_SEED:-0}"
source "$MINE/train_memory_run.sh"
