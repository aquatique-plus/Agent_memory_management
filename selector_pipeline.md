# Selector pipeline (next_signal)

This branch (`selector_whole_pipeline`) holds the code of the whole selector pipeline in `code/`. This document explains the pipeline, which decides which sessions get local rerolls in Memory-R2 Stage 2, and how the `next_signal` run was produced.

The code comes from Bouchet: `/nfs/roberts/project/cpsc4880/cpsc4880_hw627/memory-r2-next` (a copy of `memory-r2-merge` plus the `signal` mode, extra training questions and related changes).
All of that checkout is in `code/`: `code/src/` is its Memory-R2 / verl code (including the changes the selector needs), with `code/selector_pipeline/` and the run scripts next to it. The top-level `src/`, `analysis/` and `scripts/` are unchanged from `main`.

Not included: `logs/`, `outputs/`, `wandb/`, `cache/`, `judge_cache_*.json`, `.scratch/`, `__pycache__/`, data, checkpoints and models. They stay on Bouchet scratch (paths at the end).

---

## 1. Overview

Each iteration (one epoch):

```
training conversations (LoCoMo, 16 sessions each)
        │
        ▼
① global rollout: GLOBAL_N=8 complete pathways per conversation (16 sessions written to memory in order)
   fact extractor (hf_fixed, frozen) → memory manager (hf_fixed, PPO) → memory
   answer agent (gpt-oss-120b, frozen) answers after every session → per-question F1
        │
        ▼
② SessionAllocator.select(): pick SESSIONS=8 sessions per conversation to reroll
   (mode = random / v / vu / lp / ts / signal; next_signal uses signal)
        │
        ▼
③ reroll_sessions(): each chosen (conversation, session) is regenerated k=4 times from the
   SAME pre-session memory snapshot (sampled, never greedy) and scored at once on all questions
   available at that session (the later sessions are not replayed)
   reward_b = 0.7 × QA(this session's questions) + 0.3 × QA(earlier sessions' questions) − group mean
        │
        ▼
④ observe_signal(): learning signal of each reroll group = std of its 4 raw branch rewards
        │
        ▼
⑤ one PPO (reinforce_plus_plus) update of the memory manager on global + local trajectories
⑥ save selector.json, append one line to selector_metrics.jsonl
```

Roles:

| Role | Model | Trained |
|---|---|---|
| fact extractor (`meta_thinking`) | `hf_fixed` | no, vLLM inference only |
| memory manager (`reasoning`) | `hf_fixed` (same init, separate weights) | yes, PPO |
| answer agent (training QA reward, F1) | `gpt-oss-120b` via vLLM server | no |
| LLM judge (evaluation only) | `gpt-4o-mini` | no |
| answer agent at test time | `aa_grpo` (gpt-oss for the `_ansoss` results) | no |

---

## 2. Session allocation (core: `selector_pipeline/allocation.py`)

`SessionAllocator` is one interface for every comparison arm:

```
p(session) = (1 − exploration) · softmax(score / temperature) + exploration / N
```

`sessions_per_conversation` sessions are drawn without replacement inside each conversation. In every mode except `random`, each session is drawn once before any session is drawn twice.

| mode | score |
|---|---|
| `random` | 0 for all sessions (uniform) |
| `v` | z(V): reproducible variance (see `signals.py`) |
| `vu` | z(V)·n/(n+1) + z(U with the position trend removed) |
| `lp` | learning progress: z(G)·m/(m+1) + U prior (fades with n) + UCB exploration bonus |
| `ts` | Thompson sampling on the gains, with a shrinkage prior |
| **`signal`** | **mean of the last `signal_window`=3 reroll signals / mean signal of the conversation's sessions + explore·√(ln(N+1)/(n+1))** |

**signal mode** (used by next_signal):

- The signal of a reroll is the standard deviation of the group's k **raw** branch rewards (`observe_signal`). The GRPO gradient of the group scales with it. Normalized advantages hide this scale, so the raw rewards are used. A group whose branches all score the same gives no gradient.
- Same idea as SEC / DUMP: the signal is available immediately, with no need to wait for the next iteration's scores (unlike the gains of `lp`).
- n is the number of times the session was rerolled, N the number of rerolls in the conversation. The UCB term gives rarely drawn sessions another chance.
- Counts are updated only after the whole conversation has been drawn, so the UCB bonus of later draws in an iteration does not depend on earlier draws of the same iteration.
- Defaults: `exploration=0.2`, `temperature=1.0`, `explore_bonus=0.5`, `signal_window=3`.

Gains, V and signals are measured and logged in every mode for comparison; only the corresponding mode scores by them. State is keyed by (conversation, session), never by session number alone. `allocation.py` and `signals.py` import neither torch nor verl, so they can be tested on their own.

---

## 3. Files

### `code/selector_pipeline/`

| File | Purpose |
|---|---|
| `allocation.py` | `SessionAllocator` (all modes above), `branch_reward`, `split_scores`, … |
| `allocation_rollout.py` | `reroll_sessions()`: k sampled reruns from one snapshot, scored at once (no suffix replay) |
| `separated_trainer.py` | Connects the selector / allocator to verl's separated PPO trainer: global rollout → selection → reroll → rewards → PPO update → checkpoint and metrics |
| `signals.py` | V (covariance of branch scores between different questions) and U (share of facts that change or advance an earlier fact, position trend removed) |
| `update_labels.py` | U labels of the training sessions from the local answer server (once per run; reuses `merge_vu`'s `u_labels.json`) |
| `selector.py`, `pipeline.py`, `train.py` | The older learnable hierarchical selector (linear softmax + REINFORCE), used when allocation is off; `train.py` is a mockable orchestration harness |
| `_pipeline_orig.py`, `notes/scheme_v1_old_selector.md` | Archive of the older scheme |
| `prepare_locomo16_stage2.py` | Builds the 16-session Stage 2 data (`processed_stage2`) from `locomo10.json` |
| `gen_extra_qa.py`, `build_extra_data.py` | Extra training questions written by gpt-oss (priority on facts that change or advance an earlier fact, each one verified), then `processed_stage2_extra`; val and test unchanged |
| `show_progress.py` | Training progress |
| `eval/convert_ckpt.py` | FSDP checkpoint → HF, for evaluation |
| `tests/` | Unit tests (allocation, lp, signals, merge, qa_dump, date_normalizer, …) |
| `README.md` | Description of the older hierarchical selector |

### Scripts in `code/`

| File | Purpose |
|---|---|
| `run_next.sh` | **Entry point of the next_\* experiments** (`MODE=signal` is next_signal); builds the overrides and runs `sbatch run_h200.sbatch` |
| `run_h200.sbatch` | Slurm job: environment and ports, then `bash.sh` |
| `bash.sh` | Starts the gpt-oss answer server (`rema-gptoss` env), then the trainer in the `rema` env |
| `start_answer_server.sh` / `stop_answer_server.sh` | Start / stop the answer server on its own |
| `gen_extra.sbatch` | Builds the extra-question dataset |
| `run_eval_merge.sbatch` | Held-out test evaluation (7 conversations × 16 sessions, 719 questions, greedy) |
| `check_reroll.py` | Step 0 before the experiment: does a reroll help, and do sessions differ? (with a placebo check) |
| `check_run.py`, `CHECKLIST.md` | Checks while a run is going: is each change actually in effect? |
| `compare_runs.py` | Compares two runs |
| `run_merge.sh`, `run_full*.sh`, `run_smoke_tiny*.sh`, `bash_eval.sh` | Entry points of the previous generation (merge_vu / merge_random) and smoke tests |
| `run_tests.sh` | Unit tests |

### Selector-related changes in `code/src/` (relative to upstream Memory-R2)

- `verl/workers/reward_manager/rema.py`: keeps per-question scores (`REMA_KEEP_QA_SCORES`, `take_qa_scores`), so the k rerolls use the same questions.
- `verl/rema_separated_trainer/{config/ppo_trainer.yaml, ppo/ray_trainer.py, ppo/multi_agent_rollout.py}`: `trainer.selector_stage2.*` config and hooks.
- `rema_trainer/memory/utils/date_normalizer.py`: relative dates converted to absolute dates in code (`REMA_DATE_NORMALIZE`).
- `rema_trainer/memory/utils/near_duplicate.py` + `memory_core/memory.py`: near-duplicate INSERTs within a session are merged (`REMA_DEDUP`).
- `qa_prompt_generator.py` / `prompt_generator.py`: after an UPDATE the first date is kept and `last_updated` is added (`REMA_SHOW_UPDATE_DATES`).
- `judge_llm.py`: answer-agent lengths and judge settings.

---

## 4. next_signal configuration

Submitted with `run_next.sh`, equivalent to:

```bash
cd code
MODE=signal RUN=next_signal ./run_next.sh
```

(`selector.json` records `mode: signal`; each iteration has 16 global pathways, i.e. 2 training conversations × 8.)

| Setting | Value |
|---|---|
| Training data | `processed_stage2_extra` (training conversations with extra questions; val/test identical to `processed_stage2`) |
| Global pathways per conversation | 8 (`actor_rollout_ref.rollout.n`) |
| Rerolled sessions per conversation | 8 (`allocation.sessions_per_conversation`) |
| Branches per reroll k | 4 (`local_rollout_n`) |
| Reroll reward | 0.7 × this session's QA + 0.3 × earlier sessions' QA, minus the group mean; no UPDATE bonus (`reasoning_update_bonus_weight=0`) |
| entropy_coeff | 0.005 |
| Lengths | memory manager prompt 28672 / response 4096, 4 chunks per session; answer agent prompt 12288 / response 4096 (including reasoning) |
| Training | 30 iterations, checkpoint every 5 (steps 5, 10, …, 30) |
| Resources | 4×H200: GPU0 gpt-oss (TP1), GPU1 extractor, GPU2–3 memory manager |
| Shared fixes | `REMA_DATE_NORMALIZE=1 REMA_SHOW_UPDATE_DATES=1 REMA_DEDUP=1` (each can be switched off for ablations) |

Other uses of `run_next.sh`:

```bash
cd code
DRY=1 MODE=signal ./run_next.sh            # print the sbatch command, submit nothing
MODE=random CHECK=8 ./run_next.sh          # 8 iterations of random first, then check_reroll.py
SMOKE=1 MODE=signal ./run_next.sh          # 1 iteration on tiny data
GPUS=3 / GPUS=2                            # 3-GPU or 2-GPU (gpu_devel) layout
HOME_OUT=1                                 # all outputs under $HOME/memr2_tests (no checkpoints, no wandb)
```

Comparison arms use the same script: `MODE=random`, `MODE=lp`, `MODE=ts` (`next_ts`).

---

## 5. Evaluation

```bash
cd code
sbatch run_eval_merge.sbatch <tag> ...     # tag = base / <mode>:<step> etc., see the comment at the top of the script
```

- Checkpoints are converted to HF (`selector_pipeline/eval/convert_ckpt.py`), then run on test with the same lengths, chunks, date fixes and dedup as in training.
- Answers by `aa_grpo` (by gpt-oss for the `_ansoss` results); judge gpt-4o-mini.
- Results: `$S/eval_merge/test_results/next_signal_step{5,10,15,20,25,30}{,_ansoss}{,_judge}.json`.

---

## 6. Environment and paths (Bouchet)

- Code: `/nfs/roberts/project/cpsc4880/cpsc4880_hw627/memory-r2-next`
- `S=/nfs/roberts/scratch/cpsc4880/cpsc4880_hw627/memory2`
  - data: `$S/data/locomo/processed_stage2_extra`
  - run outputs: `$S/test-outputs/next_signal/` (`selector.json`, `selector_metrics.jsonl`, `qa_scores.jsonl`, `u_labels.json`)
  - checkpoints: `$S/checkpoints/verl_examples/next_signal`
  - memory snapshots: `$S/memory_snapshots_next_signal`
  - evaluation: `$S/eval_merge/{models,qa_dumps,test_results}/`
- Python envs: `/nfs/roberts/project/cpsc4880/cpsc4880_hw627/envs/{rema,rema-gptoss}`; the gpt-oss env also needs `src/requirements-gptoss-trainer.txt`
- API keys are read from `$HOME/.memory_r2_keys` (`JUDGE_API_KEY`, `WANDB_API_KEY`) and are **not in the repository**.

All absolute paths in the scripts point to Bouchet. On another machine, change `P` / `S` and the `cd` paths in `run_next.sh`, `bash.sh`, `run_h200.sbatch`, etc.

## 7. Tests

```bash
cd code
python3 -m unittest discover -s selector_pipeline/tests -v
```
