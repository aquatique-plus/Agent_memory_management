#!/bin/bash
#SBATCH --job-name=memr2_8s_ins_topicfact_ftrew_bgprev_guard
#SBATCH --output=/home/wf287/scratch_pi_qc88/wf287/memory_r2/logs/slurm_%x_%j.out
#SBATCH --partition=gpu_h200 --time=07:00:00
#SBATCH --nodes=1 --ntasks=1 --gres=gpu:h200:2 --cpus-per-task=12 --mem=440G
# 2026-12-02: = train_8sess_insert_topicfact_bgprev_guard.sbatch (training QA retrieval topic30 + fact30, no time filter;
# eval topic_time) + fact/topic preference reward (rema.py, train split only): per QA with evidence,
#   bonus = 0.2 * (2 * w_f - 1) * (fact_hit - topic_hit),  w_f = sigmoid((peak - 0.10) / 0.03),  in [-0.2, 0.2]
# (user 2026-12-02: keep only the preference part; 0 when fact and topic hit the same evidence)
# fact_hit / topic_hit = share of evidence dia_ids in the top 30 by question vs fact / topic; peak = fact top1 - mean(rank
# 2..10) (0.10 = median on the topictime_bgprev_guard test banks). High fact peak -> fact-only hits rewarded and
# topic-only hits penalised; low peak -> the reverse. Added to the QA's F1 in the reward only; val/test F1 and the best-on-val choice stay pure F1
# (logged: train/ft_reward_{bonus,fact_hit,topic_hit,peak,w_fact,f1_pure}).
#
#
# = train_8sess_insert_topictime.sbatch + bgprev extractor background (rollout.extractor_background=prev_turns: the extractor also
# sees the 4 dialogue turns (2 exchanges) before each window as background only) + guard (extractor_background_guard=True: BG_GUARD_DETAIL rules; as train_16sess_joint_bgprev_guard).
# Insert-only 8-session run with topic/time memory entries (memory_core/topic_time.py); otherwise = 3222791
# (scripts/config_summary.md; train_8sess_insert.sbatch: seed 2843377488, 10 epochs, compression 0.3, 4 turns).
#  - extractor (MEMORY_REASONER_TOPIC_PROMPT): every fact also has a `topic` of <= 4 words;
#  - each INSERT stores fact + topic + speaker + absolute time: the fact's own time, else the time of the most similar
#    timed sentence of its source turn if cosine (text-embedding-3-small) >= 0.30, else the session date
#    (threshold: scripts/analysis/topic_time/calib_threshold.py, acc 0.717 on 223 gpt-4o "same episode incl.
#    reactions" labels; always-session-date 0.372);
#  - QA retrieval REMA_QA_RETRIEVAL=topic_time, both speakers pooled: question with an absolute time -> entries whose
#    time overlaps, top 15 each of question vs fact / question vs topic / stripped question vs stripped fact /
#    stripped question vs topic, deduplicated (<= 60); else top 30 by topic + top 30 by fact; answer prompt
#    qa_topic_time.txt with relative time phrases in facts replaced by absolute dates;
#  - train/val QAs: locomo-audit score-corrupting questions dropped (scripts/data/make_locomo_auditdrop.py);
#    test conversations unchanged.
# Submit with: bash scripts/train/0-8sess/submit_train_eval.sh train_8sess_insert_topicfact_ftrew_bgprev_guard.sbatch

export STAGES_OVERRIDE=8 NUM_EPOCHS=10 DATA_SEED=2843377488 COMPRESSION_PENALTY=0.3 SKIP_FINAL_TEST=1
export INPUT_JSON=/home/wf287/project_pi_qc88/wf287/memory_r2/src/data/locomo/locomo10_auditdrop_trainval.json
export REMA_QA_RETRIEVAL=topic_fact REMA_QA_TOPIC_TIME_K_TIME=15 REMA_QA_TOPIC_TIME_K_NOTIME=30
export REMA_EVAL_QA_RETRIEVAL=topic_time
export REMA_FT_REWARD_LAMBDA=0.2 REMA_FT_REWARD_PEAK_CENTER=0.10 REMA_FT_REWARD_PEAK_TEMP=0.03 REMA_FT_REWARD_K=30 REMA_FT_REWARD_MODE=pref
export EXTRA_FLAGS="+actor_rollout_ref.rollout.insert_only=True +actor_rollout_ref.rollout.memory_topic_time=True +actor_rollout_ref.rollout.topic_time_sim_threshold=0.30 +actor_rollout_ref.rollout.extractor_background=prev_turns +actor_rollout_ref.rollout.extractor_background_guard=True" EXP_TAG=insertonly_topicfact_ftrew_bgprev_guard
source /home/wf287/project_pi_qc88/wf287/memory_r2/scripts/train/train_memory_h200x2_timeshare.sbatch
