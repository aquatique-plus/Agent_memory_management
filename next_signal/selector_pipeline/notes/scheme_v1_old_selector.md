# 旧方案（v1）：2026-11-16 14:20 在 crimson 上启动的那次训练

训练日志：`logs/train_20261116_142014.log`
结果：`/data28/user/hw627/memory2/test-outputs/selector_stage2_cotrain/`（`selector_metrics.jsonl`、`selector.json`）
第 1 个 iteration 的备份：`/data28/user/hw627/memory2/test-outputs/selector_stage2_cotrain/runs/2026-11-16_1420_iter1_success_old_selector/`

> 代码之后已经改成新方案（v2：learnability selector + 4 条 pathway + local 采样 4 次 + 组内基线）。
> 想重跑 v1，需要用命令行参数把下面"关键配置"里的值覆盖回去。

## 1. 角色和模型
| 角色 | 模型 | 训不训 | 放在哪 |
|---|---|---|---|
| fact extractor（meta_thinking） | `hf_fixed` | 冻住，只做推理 | GPU 0、1，vLLM 显存比例 0.84 |
| memory manager（reasoning） | `hf_fixed`（同样的初始权重，单独一份） | **训练**（PPO） | GPU 2、3，FSDP + vLLM 0.5，参数和优化器都 offload 到 CPU |
| answer agent | `gpt-oss-120b` | 不训 | 独立 vLLM 服务，GPU 0、1，TP=2，显存比例 0.62 |
| LLM judge | `gpt-4o-mini`（OpenAI API） | — | 训练中不调用；训练的 reward 是 F1 |

## 2. 数据
- LoCoMo stage 2：2 段对话（conv-43、conv-47），每段 16 个 session；
- 每个 session 切成 6 段（`abstract_chunks_per_session: 6`），对应 6 轮 turn：每一轮里 fact extractor 抽 facts，memory manager 做 ADD/UPDATE/DELETE。

## 3. 一个 iteration（= 一个 epoch）的流程
1. **global rollout**：每段对话跑 **2 条** pathway（`rollout.n: 2`），按 session 顺序 1→16 跑完。每个 session 是一个 batch（2 段对话 × 2 条 = 4 行），记忆通过快照一个 session 一个 session 往下传。
2. **global 打分**：answer agent 根据记忆回答每个 session 的 QA，用 F1 打分，得到：
   - session QA（`per_session_f1`）：这个 session 的问题答得怎么样；
   - terminal QA（`acc`）：整条 pathway 最终的 QA。
3. **selector 挑选**（每段对话各挑一次，只在这段对话自己的 pathway 之间比较）：
   - **挑 pathway**（2 选 1）：特征是 (1, pathway QA, session QA 的均值/最小值/最大值)，初始权重 `[0, 2, 0, 0, 0]`，也就是偏向 QA 高的 pathway；
   - **挑 session**（16 选 1）：特征是 (1, 这个 session 的 QA, 各 pathway 上的平均 QA, 各 pathway 之间的标准差, 位置)，初始权重 `[0, −2, 0, 1, 0]`，也就是偏向 **QA 低、分歧大** 的 session；
   - 都是按 softmax 概率抽样。**没有先验分，也没有混入随机探索**。加权比较弱：最可能和最不可能的 session 之间，概率最多只差约 7 倍。
4. **local rollout**：
   - 从选中 pathway 在这个 session 之前的记忆快照出发，**把选中的 session 重跑 1 次**（只采样 1 次）；
   - 然后把后面的 session 一直**重放到第 16 个**（每个也只跑 1 次），记忆放在独立的分支命名空间里，不影响 global；
   - 每个 session 都调用 answer agent 打分。
5. **reward**：
   - **selector**：
     `0.7 × (local QA − global 的 session QA) + 0.3 × (terminal QA − global 的 pathway QA) + 0.25 × UPDATE 占比 × max(上面的提升, 0)`
     用 REINFORCE 更新，baseline 是滑动平均（momentum 0.9），学习率 0.05。
   - **memory manager**：训练数据是全部 global 轨迹（16 个 session × 4 行），加上全部 local 重放的轨迹：
     - `qa_mix = 0.7 × session QA + 0.3 × terminal QA`；
     - `bonus = 0.05 × UPDATE 占比`，前提是 qa_mix ≥ 基准。基准的取法：global 用同一个 session 2 条 rollout 的平均值；local 用对应的那条 global 轨迹；
     - `reward = qa_mix + bonus`（**绝对值，不减组内平均**）；
     - reward 放在最后一轮 turn 上，turn 级折扣 γ = 0.95，advantage 用 REINFORCE++（在整个 batch 上做标准化）；
     - PPO 参数：1 个 epoch，学习率 1e-6，clip 0.2，entropy 系数 0.001。
6. 保存 `selector.json`，往 `selector_metrics.jsonl` 追加一行；每 10 个 iteration 存一次模型 checkpoint。

## 4. 关键配置（想重跑 v1 就覆盖成这些值）
```
actor_rollout_ref.rollout.n=2
trainer.selector_stage2.learnability_prior=false
trainer.selector_stage2.local_rollout_n=1
trainer.selector_stage2.group_baseline=false
trainer.selector_stage2.checkpoint_path=/data28/user/hw627/memory2/test-outputs/selector_stage2_cotrain/selector.json
trainer.selector_stage2.metrics_path=/data28/user/hw627/memory2/test-outputs/selector_stage2_cotrain/selector_metrics.jsonl
trainer.experiment_name=locomo_selector_stage2_cotrain
```
其他不变：`local_qa_weight 0.7`、`reasoning_update_bonus_weight 0.05`、`update_preference_weight 0.25`、`max_prompt_length 16384`、`max_response_length 1024`、`total_epochs 30`、`save_freq 10`。

## 5. 第 1 个 iteration 的结果（15:20 跑完）
- global 平均 QA 0.333；
- conv-43 挑了 session 6：local QA 0.20 → 0.18，selector reward −0.008；
- conv-47 挑了 session 3：local QA 0.20 → 0.92，selector reward +0.598；
- memory manager：pg_loss 0.089、grad_norm 0.065、entropy 0.053；UPDATE 占比 66%，bonus 触发率 53%；
- 每个 iteration 大约 60 分钟（global 23 分钟 + local 32 分钟 + 参数更新 4 分钟）。

## 6. 这一版已经包含的修复
- local rollout 重跑的是 selector 真正选中的 session（之前因为变量名冲突，总是重跑最后一个）；
- memory manager 的 reward 用的是 `reasoning_input_ids`（之前报 `KeyError: 'input_ids'`）；
- 唤醒 vLLM 之前先 `empty_cache()`（之前 OOM）；
- answer agent（gpt-oss）和 judge（gpt-4o-mini）分开调用，answer 的缓存 key 里带了模型名。

## 7. 和新方案（v2）的区别
| | v1（这次） | v2（之后） |
|---|---|---|
| 挑 session | 手写的初始权重，偏向低 QA | **learnability 先验**（4p(1−p) + 2·std）× 2.5 + 可学习权重（从 0 开始） |
| 挑 pathway | 偏向 QA 高的 | 相对 QA 先验 × 3.0 + 可学习权重 |
| 探索 | 无 | 20% 均匀随机 |
| global pathway 数 | 2 | 4 |
| local 采样数 | 1 | 4（4 条分支各自重放到最后） |
| memory manager 的 reward | 绝对值 qa_mix + bonus | **减去组内平均**（GRPO 式）+ bonus |
| 结果目录 | `selector_stage2_cotrain/` | `selector_stage2_learnability/` |
