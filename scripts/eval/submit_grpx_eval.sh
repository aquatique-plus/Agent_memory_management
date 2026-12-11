#!/bin/bash
# grpx eval (2026-12-07 read rule; B10 + grpx = judge 0.900-0.906): re-read the banks of an existing eval run with
#   B10 eval retrieval (topic_time.select_entries, k_time 15 / k_notime 30, sim >= 0.1)
#   + for the top 10 hits, up to 15 bank entries from the same session within 2 preceding turns (speech acts kept)
#   + entries grouped into events (same session, turns <= 2 apart) in the prompt (qa_topic_time_grouped.txt)
# answer agent gpt-oss-120b (1 H200), judge gpt-4o-mini. No memory building: the banks come from BANK_RUN.
#
# Usage (from anywhere):
#   bash scripts/eval/submit_grpx_eval.sh                        # B10 test banks, variants base,grpx (base = same-time noise ref)
#   BANK_RUN=<eval run tag> bash scripts/eval/submit_grpx_eval.sh   # banks of another eval run (qa_dumps/<tag>/memory_bank/final)
#   VARIANTS=grpx bash scripts/eval/submit_grpx_eval.sh          # grpx only
# BANK_RUN is the eval run tag, i.e. the name of results/<tag>.json and qa_dumps/<tag>/ (e.g. test8_b10_<timestamp>).
# Output: $SCRATCH/qa_dumps/regroup_<jobid>/{score_<v>.json, summary.txt}; log logs/slurm_memr2_regroup_<jobid>.out
set -euo pipefail
REPO=/nfs/roberts/project/pi_qc88/wf287/memory_r2
SCRATCH=/nfs/roberts/scratch/pi_qc88/wf287/memory_r2
BANK_RUN=${BANK_RUN:-test8_insertonly_topicfact_ftrew_bgprev_guard_oss120b_20261202_235146}
VARIANTS=${VARIANTS:-base,grpx}
[ -f $SCRATCH/results/$BANK_RUN.json ] || { echo "missing $SCRATCH/results/$BANK_RUN.json"; exit 1; }
ls $SCRATCH/qa_dumps/$BANK_RUN/memory_bank/final/*.json >/dev/null 2>&1 || { echo "no banks in $SCRATCH/qa_dumps/$BANK_RUN/memory_bank/final"; exit 1; }
cd $REPO/scripts/analysis/topic_time
BANK_RUN=$BANK_RUN VARIANTS=$VARIANTS sbatch --export=ALL regroup_replay.sbatch
