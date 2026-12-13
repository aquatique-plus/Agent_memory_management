# Selector pipeline（next_signal）

本文档说明 `next_signal/` 下的代码：Memory-R2 Stage 2 里“选哪些 session 做局部重练（reroll）”的 selector pipeline，以及 `next_signal` 这个 run 是怎么跑出来的。

代码来自 Bouchet：`/nfs/roberts/project/cpsc4880/cpsc4880_hw627/memory-r2-next`（`memory-r2-merge` 的一个拷贝，加上 `signal` 模式、额外训练题等改动）。
`next_signal/src/` 是这份 checkout 自带的 Memory-R2 / verl 代码，包含 selector 需要的改动。它和仓库根目录的 `src/` 是**两份独立的代码**，根目录的 `src/` 没有改动。

没有上传的内容：`logs/`、`outputs/`、`wandb/`、`cache/`、`judge_cache_*.json`、`.scratch/`、`__pycache__/`，以及数据、checkpoint、模型。这些都还在 Bouchet scratch 上（路径见文末）。

---

## 1. 整体流程

每个 iteration（一个 epoch）做下面几件事：

```
训练对话 (LoCoMo, 16 sessions/对话)
        │
        ▼
① global rollout：每段对话跑 GLOBAL_N=8 条完整 pathway（16 个 session 依次写记忆）
   fact extractor (hf_fixed, 冻结) → memory manager (hf_fixed, PPO 训练) → 记忆
   answer agent (gpt-oss-120b, 冻结) 在每个 session 结束时答题 → 逐题 F1
        │
        ▼
② SessionAllocator.select()：每段对话选 SESSIONS=8 个 session 做 reroll
   (mode = random / v / vu / lp / ts / signal；next_signal 用 signal)
        │
        ▼
③ reroll_sessions()：每个被选中的 (对话, session) 从同一份 pre-session 记忆快照出发，
   采样重跑 k=4 次（不 greedy），立即在当时可见的全部题上打分（不重放后面的 session）
   reward_b = 0.7 × QA(本 session 的题) + 0.3 × QA(之前 session 的题) − 组均值
        │
        ▼
④ observe_signal()：记录每个 reroll 组的 learning signal = 4 个 branch 原始 reward 的标准差
        │
        ▼
⑤ memory manager 用 global + local 轨迹做一次 PPO (reinforce_plus_plus) 更新
⑥ 保存 selector.json，写一行 selector_metrics.jsonl
```

角色：

| 角色 | 模型 | 是否训练 |
|---|---|---|
| fact extractor（`meta_thinking`） | `hf_fixed` | 否，只做 vLLM 推理 |
| memory manager（`reasoning`） | `hf_fixed`（同一个初始化，独立权重） | 是，PPO |
| answer agent（训练时的 QA reward，F1） | `gpt-oss-120b`，vLLM server | 否 |
| LLM judge（只用于评测） | `gpt-4o-mini` | 否 |
| 测试时的 answer agent | `aa_grpo`（以及 `_ansoss` 结果里的 gpt-oss） | 否 |

---

## 2. Session allocation（核心：`selector_pipeline/allocation.py`）

`SessionAllocator` 为所有对照实验提供同一套接口：

```
p(session) = (1 − exploration) · softmax(score / temperature) + exploration / N
```

在每段对话内部不放回地抽 `sessions_per_conversation` 个 session。除 `random` 之外的模式，每个 session 都要先被抽到一次，才会有 session 被抽第二次。

| mode | score |
|---|---|
| `random` | 全部为 0，即均匀抽 |
| `v` | z(V)：可复现的方差（见 `signals.py`） |
| `vu` | z(V)·n/(n+1) + z(U 去掉位置趋势) |
| `lp` | learning progress：z(G)·m/(m+1) + U 先验（随 n 衰减）+ UCB 探索项 |
| `ts` | 对 gain 做 Thompson sampling，带收缩先验 |
| **`signal`** | **最近 `signal_window`=3 次 reroll signal 的均值 / 本对话所有 session 的平均 signal + explore·√(ln(N+1)/(n+1))** |

**signal 模式**（next_signal 用的就是这个）：

- 一次 reroll 的 signal = 该组 k 个 branch **原始** reward 的标准差（`observe_signal`）。GRPO 这一组的梯度和它成正比：归一化后的 advantage 会把这个量藏起来，所以要用原始 reward。如果一组 branch 的分数全部相同，就没有梯度。
- 思路和 SEC / DUMP 一样：信号是即时的，不用像 `lp` 那样等下一轮的分数才能算 gain。
- n 是这个 session 被 reroll 的次数，N 是本对话的 reroll 总次数。UCB 项让很少被抽到的 session 还有机会。
- 一段对话的 counts 在整段抽完后才更新，所以同一轮里后面几次抽样的 UCB 项不受前面几次影响。
- 默认参数：`exploration=0.2`，`temperature=1.0`，`explore_bonus=0.5`，`signal_window=3`。

不论哪个模式，gain、V 和 signal 都会算出来写进日志，方便对比；只有对应的那个模式会拿它来打分。状态按 (conversation, session) 存，不只按 session 编号。`allocation.py` 和 `signals.py` 不 import torch 或 verl，可以单独测试。

---

## 3. 文件说明

### `next_signal/selector_pipeline/`

| 文件 | 作用 |
|---|---|
| `allocation.py` | `SessionAllocator`（上面各个模式）、`branch_reward`、`split_scores` 等 |
| `allocation_rollout.py` | `reroll_sessions()`：从同一份快照采样重跑 k 次并立即打分（不重放后缀） |
| `separated_trainer.py` | 把 selector / allocator 接进 verl 的 separated PPO trainer：global rollout → 选择 → reroll → 加 reward → PPO 更新 → 写 checkpoint 和 metrics |
| `signals.py` | V（不同题之间 branch 分数的协方差）和 U（“改变 / 推进旧事实”的事实占比，去掉位置趋势） |
| `update_labels.py` | 用本地 answer server 给训练 session 打 U 标签（每个 run 只打一次，会复用 `merge_vu` 的 `u_labels.json`） |
| `selector.py`、`pipeline.py`、`train.py` | 旧的可学习层级 selector（线性 softmax + REINFORCE）。不开 allocation 时用它；`train.py` 是可以 mock 的编排 harness |
| `_pipeline_orig.py`、`notes/scheme_v1_old_selector.md` | 旧方案留档 |
| `prepare_locomo16_stage2.py` | 从 `locomo10.json` 生成 16-session 的 Stage 2 数据（`processed_stage2`） |
| `gen_extra_qa.py`、`build_extra_data.py` | 用 gpt-oss 给训练对话出额外题（优先出“改变 / 推进旧事实”的题，并逐题校验），再生成 `processed_stage2_extra`；val 和 test 不变 |
| `show_progress.py` | 查看训练进度 |
| `eval/convert_ckpt.py` | FSDP checkpoint 转 HF 格式，用于评测 |
| `tests/` | 单元测试（allocation、lp、signals、merge、qa_dump、date_normalizer 等） |
| `README.md` | 旧的层级 selector 的说明 |

### `next_signal/` 根目录脚本

| 文件 | 作用 |
|---|---|
| `run_next.sh` | **next_* 系列实验的入口**（`MODE=signal` 即 next_signal），拼好参数后 `sbatch run_h200.sbatch` |
| `run_h200.sbatch` | Slurm 作业：设环境和端口，调用 `bash.sh` |
| `bash.sh` | 启动 gpt-oss answer server（`rema-gptoss` env），再在 `rema` env 里启动 trainer |
| `start_answer_server.sh` / `stop_answer_server.sh` | 单独启停 answer server |
| `gen_extra.sbatch` | 生成额外训练题的数据集 |
| `run_eval_merge.sbatch` | 在 held-out test 上评测（7 段对话 × 16 session，719 题，greedy） |
| `check_reroll.py` | 实验前的第 0 步：reroll 有没有带来 gain？session 之间有没有差异？（含 placebo 对照） |
| `check_run.py`、`CHECKLIST.md` | 边跑边查：逐项检查改动是否生效 |
| `compare_runs.py` | 对比两个 run |
| `run_merge.sh`、`run_full*.sh`、`run_smoke_tiny*.sh`、`bash_eval.sh` | 前一代（merge_vu / merge_random）和 smoke test 的入口 |
| `run_tests.sh` | 跑单元测试 |

### `next_signal/src/` 里和 selector 相关的改动（对比 Memory-R2 原版）

- `verl/workers/reward_manager/rema.py`：保存逐题分数（`REMA_KEEP_QA_SCORES`，`take_qa_scores`），保证 k 次 reroll 用同一套题。
- `verl/rema_separated_trainer/{config/ppo_trainer.yaml, ppo/ray_trainer.py, ppo/multi_agent_rollout.py}`：`trainer.selector_stage2.*` 配置和接入点。
- `rema_trainer/memory/utils/date_normalizer.py`：用代码把相对日期换算成绝对日期（`REMA_DATE_NORMALIZE`）。
- `rema_trainer/memory/utils/near_duplicate.py` + `memory_core/memory.py`：合并同一 session 里近似重复的 INSERT（`REMA_DEDUP`）。
- `qa_prompt_generator.py` / `prompt_generator.py`：UPDATE 之后保留首次日期，并加 `last_updated`（`REMA_SHOW_UPDATE_DATES`）。
- `judge_llm.py`：answer agent 的长度设置；judge 的配置。

---

## 4. next_signal 的配置

由 `run_next.sh` 提交，等价于：

```bash
cd next_signal
MODE=signal RUN=next_signal ./run_next.sh
```

（`selector.json` 中记录的 `mode` 为 `signal`；每个 iteration 有 16 条 global pathway，即 2 段训练对话 × 8。）

| 设置 | 值 |
|---|---|
| 训练数据 | `processed_stage2_extra`（训练对话加了额外题；val/test 与 `processed_stage2` 相同） |
| global pathways / 对话 | 8（`actor_rollout_ref.rollout.n`） |
| reroll session / 对话 | 8（`allocation.sessions_per_conversation`） |
| 每个 reroll 的 branch 数 k | 4（`local_rollout_n`） |
| reroll reward | 0.7 × 本 session QA + 0.3 × 之前 session QA，减去组均值；没有 UPDATE bonus（`reasoning_update_bonus_weight=0`） |
| entropy_coeff | 0.005 |
| 长度 | memory manager prompt 28672 / response 4096，每个 session 4 个 chunk；answer agent prompt 12288 / response 4096（含 reasoning） |
| 训练轮数 | 30 iterations，每 5 轮存一次 checkpoint（step 5, 10, …, 30） |
| 资源 | 4×H200：GPU0 gpt-oss（TP1），GPU1 extractor，GPU2–3 memory manager |
| 共享修复 | `REMA_DATE_NORMALIZE=1 REMA_SHOW_UPDATE_DATES=1 REMA_DEDUP=1`（都可以单独关掉做 ablation） |

`run_next.sh` 的其他用法：

```bash
DRY=1 MODE=signal ./run_next.sh            # 只打印 sbatch 命令，不提交
MODE=random CHECK=8 ./run_next.sh          # 先跑 8 轮 random，再用 check_reroll.py 检查
SMOKE=1 MODE=signal ./run_next.sh          # tiny 数据跑 1 轮
GPUS=3 / GPUS=2                            # 3 卡或 gpu_devel 2 卡布局
HOME_OUT=1                                 # 所有输出写到 $HOME/memr2_tests（不存 checkpoint，不开 wandb）
```

对照组用同一个脚本：`MODE=random`、`MODE=lp`、`MODE=ts`（`next_ts`）。

---

## 5. 评测

```bash
cd next_signal
sbatch run_eval_merge.sbatch <tag> ...     # tag = base / <mode>:<step> 等，见脚本开头的注释
```

- 先把 checkpoint 转成 HF 格式（`selector_pipeline/eval/convert_ckpt.py`），再在 test 上用与训练相同的长度、chunk、日期修复和去重跑一遍。
- 答题用 `aa_grpo`，`_ansoss` 后缀的结果答题用 gpt-oss；judge 用 gpt-4o-mini。
- 结果在 `$S/eval_merge/test_results/next_signal_step{5,10,15,20,25,30}{,_ansoss}{,_judge}.json`。

---

## 6. 环境与路径（Bouchet）

- 代码：`/nfs/roberts/project/cpsc4880/cpsc4880_hw627/memory-r2-next`
- `S=/nfs/roberts/scratch/cpsc4880/cpsc4880_hw627/memory2`
  - 数据：`$S/data/locomo/processed_stage2_extra`
  - run 输出：`$S/test-outputs/next_signal/`（`selector.json`、`selector_metrics.jsonl`、`qa_scores.jsonl`、`u_labels.json`）
  - checkpoint：`$S/checkpoints/verl_examples/next_signal`
  - 记忆快照：`$S/memory_snapshots_next_signal`
  - 评测：`$S/eval_merge/{models,qa_dumps,test_results}/`
- Python env：`/nfs/roberts/project/cpsc4880/cpsc4880_hw627/envs/{rema,rema-gptoss}`；gpt-oss env 另外要装 `src/requirements-gptoss-trainer.txt`
- API key 从 `$HOME/.memory_r2_keys` 读取（`JUDGE_API_KEY`、`WANDB_API_KEY`），**不在仓库里**。

脚本里的绝对路径都指向 Bouchet，换机器的话要改 `run_next.sh`、`bash.sh`、`run_h200.sbatch` 等文件里的 `P` / `S` 和 `cd` 路径。

## 7. 测试

```bash
cd next_signal
python3 -m unittest discover -s selector_pipeline/tests -v
```
