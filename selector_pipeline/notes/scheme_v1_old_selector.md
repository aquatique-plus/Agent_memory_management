# Old scheme (v1): the training run started on crimson at 2026-11-16 14:20

Training log: `logs/train_20261116_142014.log`
Results: `/data28/user/hw627/memory2/test-outputs/selector_stage2_cotrain/` (`selector_metrics.jsonl`, `selector.json`)
Backup of iteration 1: `/data28/user/hw627/memory2/test-outputs/selector_stage2_cotrain/runs/2026-11-16_1420_iter1_success_old_selector/`

> The code has since moved to the new scheme (v2: learnability selector + 4 pathways + 4 local samples + group baseline).
> To rerun v1, override the values under "Key configuration" below on the command line.

## 1. Roles and models
| Role | Model | Trained | Placement |
|---|---|---|---|
| fact extractor (meta_thinking) | `hf_fixed` | frozen, inference only | GPU 0, 1, vLLM memory fraction 0.84 |
| memory manager (reasoning) | `hf_fixed` (same initial weights, separate copy) | **trained** (PPO) | GPU 2, 3, FSDP + vLLM 0.5, params and optimizer offloaded to CPU |
| answer agent | `gpt-oss-120b` | not trained | separate vLLM server, GPU 0, 1, TP=2, memory fraction 0.62 |
| LLM judge | `gpt-4o-mini` (OpenAI API) | — | not called during training; the training reward is F1 |

## 2. Data
- LoCoMo stage 2: 2 conversations (conv-43, conv-47), 16 sessions each;
- each session is split into 6 chunks (`abstract_chunks_per_session: 6`), i.e. 6 turns: in each turn the fact extractor extracts facts and the memory manager does ADD/UPDATE/DELETE.

## 3. One iteration (= one epoch)
1. **Global rollout**: **2** pathways per conversation (`rollout.n: 2`), sessions 1→16 in order. Each session is one batch (2 conversations × 2 = 4 rows); memory is passed from session to session through snapshots.
2. **Global scoring**: the answer agent answers each session's QA from memory, scored by F1, giving:
   - session QA (`per_session_f1`): how well this session's questions are answered;
   - terminal QA (`acc`): the final QA of the whole pathway.
3. **Selector choice** (once per conversation, comparing only that conversation's pathways):
   - **pathway** (1 of 2): features (1, pathway QA, mean/min/max of session QA), initial weights `[0, 2, 0, 0, 0]`, i.e. favouring high-QA pathways;
   - **session** (1 of 16): features (1, this session's QA, mean QA across pathways, std across pathways, position), initial weights `[0, −2, 0, 1, 0]`, i.e. favouring sessions with **low QA and high disagreement**;
   - both sampled from softmax probabilities. **No prior score and no random exploration mixed in.** The weighting is weak: the most and least likely sessions differ in probability by at most about 7×.
4. **Local rollout**:
   - starting from the chosen pathway's memory snapshot before this session, **rerun the chosen session once** (1 sample only);
   - then **replay the following sessions up to session 16** (also once each), with memory in a separate branch namespace that does not affect the global one;
   - every session is scored by the answer agent.
5. **Rewards**:
   - **Selector**:
     `0.7 × (local QA − global session QA) + 0.3 × (terminal QA − global pathway QA) + 0.25 × UPDATE share × max(the improvement above, 0)`
     updated with REINFORCE, moving-average baseline (momentum 0.9), learning rate 0.05.
   - **Memory manager**: trained on all global trajectories (16 sessions × 4 rows) plus all local replay trajectories:
     - `qa_mix = 0.7 × session QA + 0.3 × terminal QA`;
     - `bonus = 0.05 × UPDATE share`, only if qa_mix ≥ baseline. Baseline: for global, the mean of the 2 rollouts of the same session; for local, the corresponding global trajectory;
     - `reward = qa_mix + bonus` (**absolute, group mean not subtracted**);
     - reward on the last turn, turn-level discount γ = 0.95, advantage by REINFORCE++ (normalized over the whole batch);
     - PPO: 1 epoch, learning rate 1e-6, clip 0.2, entropy coefficient 0.001.
6. Save `selector.json`, append one line to `selector_metrics.jsonl`; model checkpoint every 10 iterations.

## 4. Key configuration (override with these values to rerun v1)
```
actor_rollout_ref.rollout.n=2
trainer.selector_stage2.learnability_prior=false
trainer.selector_stage2.local_rollout_n=1
trainer.selector_stage2.group_baseline=false
trainer.selector_stage2.checkpoint_path=/data28/user/hw627/memory2/test-outputs/selector_stage2_cotrain/selector.json
trainer.selector_stage2.metrics_path=/data28/user/hw627/memory2/test-outputs/selector_stage2_cotrain/selector_metrics.jsonl
trainer.experiment_name=locomo_selector_stage2_cotrain
```
Unchanged: `local_qa_weight 0.7`, `reasoning_update_bonus_weight 0.05`, `update_preference_weight 0.25`, `max_prompt_length 16384`, `max_response_length 1024`, `total_epochs 30`, `save_freq 10`.

## 5. Results of iteration 1 (finished 15:20)
- mean global QA 0.333;
- conv-43 chose session 6: local QA 0.20 → 0.18, selector reward −0.008;
- conv-47 chose session 3: local QA 0.20 → 0.92, selector reward +0.598;
- memory manager: pg_loss 0.089, grad_norm 0.065, entropy 0.053; UPDATE share 66%, bonus triggered 53% of the time;
- about 60 minutes per iteration (global 23 min + local 32 min + parameter update 4 min).

## 6. Fixes already in this version
- the local rollout reruns the session the selector actually chose (a variable name clash used to make it always rerun the last one);
- the memory manager reward uses `reasoning_input_ids` (previously `KeyError: 'input_ids'`);
- `empty_cache()` before waking up vLLM (previously OOM);
- the answer agent (gpt-oss) and the judge (gpt-4o-mini) are called separately, and the answer cache key includes the model name.

## 7. Differences from the new scheme (v2)
| | v1 (this run) | v2 (later) |
|---|---|---|
| session choice | hand-set initial weights, favouring low QA | **learnability prior** (4p(1−p) + 2·std) × 2.5 + learnable weights (starting at 0) |
| pathway choice | favouring high QA | relative QA prior × 3.0 + learnable weights |
| exploration | none | 20% uniform |
| global pathways | 2 | 4 |
| local samples | 1 | 4 (each of the 4 branches replayed to the end) |
| memory manager reward | absolute qa_mix + bonus | **group mean subtracted** (GRPO-style) + bonus |
| results directory | `selector_stage2_cotrain/` | `selector_stage2_learnability/` |
