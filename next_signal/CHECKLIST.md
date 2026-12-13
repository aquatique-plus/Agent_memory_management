# memory-r2-merge：改动清单 + 边跑边查

用法：`python3 check_run.py merge_vu --last 2`（加 `--show` 看例子）。只读，不占 GPU，不调 API。
FAIL = 一定是错的；WARN = 要看一眼；INFO = 看趋势。

| # | 改了什么 | 代码 | 怎么确认做对了 |
|---|---|---|---|
| 0 | 长度：memory agent 28672 / 4096，每个 session 4 块；answer agent 12288 / 4096（含 reasoning） | `run_merge.sh`、`judge_llm.py` | 日志里的启动参数逐项等于期望值 |
| 1 | selector：分数 = V + U，概率 = 80% 按分数 + 20% 均匀；前 4 轮每个 session 各练一次 | `allocation.py`、`signals.py` | 每段对话 4 个不同 session；分数等于 V+U 两部分之和；前 4 轮没有重复 |
| 2 | 4 次重练真正随机，从同一份旧记忆出发 | `allocation_rollout.py` | 4 份记忆逐字不同；4 个 reward 全相同的组 ≤ 1/4 |
| 3 | 4 次重练用同一套题，存逐题分数 | `rema.py` | 4 次的题目编号完全一样 |
| 4 | reward = 0.7×本 session + 0.3×之前 session；没有 UPDATE 奖励；不重放到第 16 个 session | `allocation.py`、`separated_trainer.py` | 用存下的分数重算，误差 < 1e-6；bonus = 0；grad_norm > 0 |
| 5 | 相对日期由代码换算成绝对日期 | `date_normalizer.py` | 最终记忆里残留 ≤ 2% |
| 6 | UPDATE 后保留首次日期，另加 `last_updated` | `qa_prompt_generator.py`、`prompt_generator.py` | 日期等于真正更新它的那个 session；answer agent 的 prompt 里真的有 |
| 7 | 同 session 的近似重复 INSERT 合并；长条目逐句比 | `near_duplicate.py`、`memory.py` | 每次合并都打印原文，人工看有没有误合并 |
| 8 | 不再截断 | 同 0 | 撞上限 ≤ 2%（fast 是 16.5%） |
| 9 | 整体 | — | 无报错、不爆显存；F1 趋势；UPDATE 有没有又消失；checkpoint 在存 |
| 10 | V = 4 次重练里“换题也成立”的差异；U = gpt-oss 判断的“改变或推进旧事实”的占比（去掉位置影响） | `signals.py`、`update_labels.py` | V 先后两次的排名相关；打分能不能预测之后的 V；U 两次标注是否一致；人工看 U 的例子 |

两个 run：`merge_vu`（有 selector）和 `merge_random`（对照），除了选法其他都一样。对比用 `python3 compare_runs.py`；测试集评测用 `run_eval_merge.sbatch`。
第 10、20、30 轮的模型会留下来评测（中间的不留优化器状态）。

**还没做的：** 加题的数据、UPDATE 造成的重复、多个 seed。
