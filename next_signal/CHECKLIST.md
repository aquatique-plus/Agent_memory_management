# memory-r2-merge: list of changes + checks while running

Usage: `python3 check_run.py merge_vu --last 2` (add `--show` for examples). Read-only, no GPU, no API calls.
FAIL = definitely wrong; WARN = take a look; INFO = trends.

| # | What changed | Code | How to confirm it is right |
|---|---|---|---|
| 0 | Lengths: memory agent 28672 / 4096, 4 chunks per session; answer agent 12288 / 4096 (including reasoning) | `run_merge.sh`, `judge_llm.py` | Every launch argument in the log equals the expected value |
| 1 | Selector: score = V + U, probability = 80% by score + 20% uniform; in the first 4 iterations every session is trained once | `allocation.py`, `signals.py` | 4 different sessions per conversation; score equals the sum of the V and U parts; no repeats in the first 4 iterations |
| 2 | The 4 rerolls are truly random and start from the same old memory | `allocation_rollout.py` | The 4 memories differ word for word; groups whose 4 rewards are all equal ≤ 1/4 |
| 3 | The 4 rerolls use the same questions; per-question scores are stored | `rema.py` | The question ids of the 4 rerolls are identical |
| 4 | reward = 0.7×this session + 0.3×earlier sessions; no UPDATE bonus; no replay up to session 16 | `allocation.py`, `separated_trainer.py` | Recomputed from the stored scores, error < 1e-6; bonus = 0; grad_norm > 0 |
| 5 | Relative dates are converted to absolute dates in code | `date_normalizer.py` | ≤ 2% left in the final memory |
| 6 | After an UPDATE the first date is kept and `last_updated` is added | `qa_prompt_generator.py`, `prompt_generator.py` | The date equals the session that really updated it; it really appears in the answer agent prompt |
| 7 | Near-duplicate INSERTs within a session are merged; long entries compared sentence by sentence | `near_duplicate.py`, `memory.py` | Every merge prints the original text; check by hand for wrong merges |
| 8 | No more truncation | same as 0 | Hitting the limit ≤ 2% (fast: 16.5%) |
| 9 | Overall | — | No errors, no OOM; F1 trend; has UPDATE vanished again; checkpoints being saved |
| 10 | V = the difference among the 4 rerolls that holds across questions; U = share of facts that "change or advance an earlier fact" as judged by gpt-oss (position effect removed) | `signals.py`, `update_labels.py` | Rank correlation of two successive V; does the score predict the later V; do two U labellings agree; inspect U examples by hand |

Two runs: `merge_vu` (with selector) and `merge_random` (control), identical except for the selection. Compare with `python3 compare_runs.py`; evaluate on the test set with `run_eval_merge.sbatch`.
Models of iterations 10, 20 and 30 are kept for evaluation (no optimizer state in between).

**Not done yet:** extra-question data, duplicates caused by UPDATE, multiple seeds.
