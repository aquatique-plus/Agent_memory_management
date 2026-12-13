#!/usr/bin/env python3
"""Compare the selector run with its random control. Read-only, no GPU, no API.

    python3 compare_runs.py                         # merge_vu against merge_random
    python3 compare_runs.py --a merge_v --b merge_random

Only iterations finished by BOTH runs are compared. One seed per run: differences inside the
noise are called noise, and no result here proves the selector works.
"""
import argparse, collections, json, math, os, re, glob

ap = argparse.ArgumentParser()
ap.add_argument("--a", default="merge_vu"), ap.add_argument("--b", default="merge_random")
ap.add_argument("--root", default="/nfs/roberts/scratch/cpsc4880/cpsc4880_hw627/memory2")
ap.add_argument("--logs", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs"))
ap.add_argument("--last-session", type=int, default=16)
o = ap.parse_args()
A, B = o.a, o.b


def jsonl(path):
    out = []
    if os.path.exists(path):
        for line in open(path, errors="ignore"):
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def mean(x):
    x = [v for v in x if v is not None]
    return sum(x) / len(x) if x else float("nan")


def sd(x):
    m = mean(x)
    return math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1)) if len(x) > 1 else float("nan")


def smooth(x, w=3):
    return [mean(x[max(0, i - w + 1): i + 1]) for i in range(len(x))]


def spark(x):
    lo, hi = min(x), max(x)
    return "".join("▁▂▃▄▅▆▇█"[int(7 * (v - lo) / (hi - lo + 1e-12))] for v in x)


def load(run):
    t = f"{o.root}/test-outputs/{run}"
    r = {"rec": {d["iteration"]: d for d in jsonl(t + "/selector_metrics.jsonl")}, "final": {}, "step": {}, "u": {}}
    rows = collections.defaultdict(dict)
    for d in jsonl(t + "/qa_scores.jsonl"):
        # global pathways after the last session: every question of the conversation
        if not d["suffix"] and d["session_id"] == o.last_session and d["split"] == "train":
            rows[d["epoch"] + 1][d["conv_id"], d["index"]] = d["qa"]
    for it, paths in rows.items():
        r["final"][it] = mean([mean([q["f1"] for q in qa]) for qa in paths.values()])
        by = collections.defaultdict(list)
        for qa in paths.values():
            for q in qa:
                by[q["category"]].append(q["f1"])
        r.setdefault("cat", {})[it] = {c: mean(v) for c, v in by.items()}
    for f in sorted(glob.glob(o.logs + "/slurm_*.out"), key=os.path.getmtime):
        text = open(f, errors="ignore").read()
        if f"'experiment_name': '{run}'" not in text:
            continue
        for m in re.finditer(r"step:(\d+) - (reasoning_reward[^\n]*)", text):
            r["step"][int(m[1])] = {k: float(v) for k, v in re.findall(r"([a-z_]+/[a-z_0-9]+):(-?[0-9.]+)", m[2])}
    if os.path.exists(t + "/u_labels.json"):
        r["u"] = {(x["conversation_id"], x["session_id"]): x["u"] for x in json.load(open(t + "/u_labels.json"))["sessions"] if x["u"] is not None}
    return r


R = {A: load(A), B: load(B)}
its = sorted(set(R[A]["final"]) & set(R[B]["final"]) & set(R[A]["rec"]) & set(R[B]["rec"]))
print(f"A = {A}（有 selector），B = {B}（对照）")
for x in (A, B):
    print(f"  {x}: 完成 {len(R[x]['rec'])} 轮")
if not its:
    print("两边还没有共同完成的轮次，先不比。")
    raise SystemExit
print(f"  共同完成 {len(its)} 轮（第 {its[0]}–{its[-1]} 轮），只比这些")

print("\n== 1 训练曲线：每轮跑完 16 个 session 后答全部题的 F1（训练对话，8 条路径平均）")
c = {x: [R[x]["final"][i] for i in its] for x in (A, B)}
s = {x: smooth(c[x]) for x in (A, B)}
for x in (A, B):
    print(f"  {x:14s} {spark(c[x])}  " + " ".join(f"{v:.3f}" for v in c[x]))
d = [a - b for a, b in zip(c[A], c[B])]
print(f"  第 {its[0]} 轮两边都还没训练，差 {d[0]:+.3f}：这一轮的差别纯属噪声，可以当噪声大小的参考")

print("\n== 2 分数更高吗")
n = min(5, len(its))
last = {x: c[x][-n:] for x in (A, B)}
gap = mean(last[A]) - mean(last[B])
noise = math.sqrt(sd(last[A]) ** 2 / n + sd(last[B]) ** 2 / n) if n > 1 else float("nan")
print(f"  最近 {n} 轮平均：A {mean(last[A]):.3f}，B {mean(last[B]):.3f}，差 {gap:+.3f}（轮间波动约 ±{2 * noise:.3f}）")
if len(its) < 5:
    print("  → 轮数太少，先不下结论")
elif abs(gap) <= 2 * noise:
    print("  → 差别在波动范围内，看不出谁高")
else:
    print(f"  → {'A（有 selector）' if gap > 0 else 'B（对照）'}更高，但这只是一个 seed，且是训练对话上的分数")

print("\n== 3 收敛更快吗")
if len(its) < 10:
    print("  不到 10 轮，先不判断")
else:
    start = mean([c[A][0], c[B][0]])
    # common target: 80% of the way to the lower plateau, so that both runs reach it
    plateau = min(mean(last[A]), mean(last[B]))
    target = start + 0.8 * (plateau - start)
    if plateau - start < 0.03:
        print(f"  两边都没怎么涨（起点 {start:.3f}，后期 {plateau:.3f}），谈不上谁快")
    else:
        # reached and kept: from that iteration on the smoothed curve stays above the target
        def first(x):
            for i in range(len(its)):
                if all(v >= target for v in s[x][i:i + 3]):
                    return its[i]
            return None
        fa, fb = first(A), first(B)
        print(f"  共同目标 F1 {target:.3f}（起点到较低一边后期水平的 80%）：A 第 {fa} 轮到，B 第 {fb} 轮到")
        m = min(len(its), 15)
        ga, gb = mean(c[A][:m]), mean(c[B][:m])
        print(f"  前 {m} 轮的平均 F1（曲线下面积）：A {ga:.3f}，B {gb:.3f}，差 {ga - gb:+.3f}")
        if fa and fb and abs(fa - fb) <= 2:
            print("  → 相差不超过 2 轮，看不出谁快")
        elif fa and fb:
            print(f"  → {'A' if fa < fb else 'B'} 更快约 {abs(fa - fb)} 轮（一个 seed）")
        else:
            print("  → 有一边没有稳定到达目标")
    print("  注意：A 的前 4 轮是把每个 session 各练一次，真正按 V+U 选从第 5 轮开始")

print("\n== 4 selector 真的选得不同吗（前提：不同才谈得上有用）")
def groups(x, lo=5):
    return [g for i in its if i >= lo for g in R[x]["rec"][i]["allocation"]]
U = R[A]["u"] or R[B]["u"]
if its[-1] < 5:
    print("  还没到第 5 轮")
else:
    for name, f in (("V（选中组测到的）", lambda g: g.get("v_measured")),
                    ("组内标准差", lambda g: sd(g["branch_reward"])),
                    ("U（选中组的）", lambda g: U.get((g["conversation_id"], g["session_id"])))):
        va = [v for v in map(f, groups(A)) if v is not None]
        vb = [v for v in map(f, groups(B)) if v is not None]
        if va and vb:
            se = math.sqrt(sd(va) ** 2 / len(va) + sd(vb) ** 2 / len(vb)) if min(len(va), len(vb)) > 1 else float("nan")
            diff = mean(va) - mean(vb)
            print(f"  {name}: A {mean(va):.4f}（{len(va)} 组），B {mean(vb):.4f}（{len(vb)} 组），差 {diff:+.4f} ± {2 * se:.4f}" +
                  ("  → 在误差内" if not abs(diff) > 2 * se else ("  → A 更高" if diff > 0 else "  → B 更高")))
    print("  两个模型训练得不一样，V 和标准差的差别不全是选法造成的；U 只和 session 有关，最能说明选法")
    for x in (A, B):
        h = collections.Counter(g["session_id"] for g in groups(x))
        print(f"  {x} 每个 session 被选次数（第 5 轮起）: {dict(sorted(h.items()))}")

print("\n== 5 记忆的行为")
for key, name in (("memory/update_share", "UPDATE 占比"), ("memory/final_bank_size_mean", "记忆条数")):
    for x in (A, B):
        v = [R[x]["step"].get(i, {}).get(key) for i in its]
        v = [q for q in v if q is not None]
        if v:
            print(f"  {name} {x:14s} 开始 {v[0]:.3g}，现在 {mean(v[-3:]):.3g}  {spark(v)}")

print("\n== 6 测试集（7 段对话，719 题；answer agent aa_grpo，judge gpt-4o-mini）")
E = f"{o.root}/eval_merge/test_results"
def result(name):
    p, q = f"{E}/{name}.json", f"{E}/{name}_judge.json"
    f1 = json.load(open(p))["metrics"].get("val/acc/locomo") if os.path.exists(p) else None
    ju = json.load(open(q))["summary"]["overall"].get("llm_judge_mean") if os.path.exists(q) else None
    return f1, ju
short = {x: x.replace("merge_", "") for x in (A, B)}
rows = [("base", "base")] + [(f"{short[x]} 第 {k} 轮", f"{short[x]}_step{k}") for k in (10, 20, 30) for x in (A, B)]
any_ = False
for label, name in rows:
    f1, ju = result(name)
    if f1 is not None or ju is not None:
        any_ = True
        print(f"  {label:16s} F1 {100 * f1 if f1 is not None else float('nan'):.1f}  judge {100 * ju if ju is not None else float('nan'):.1f}")
if not any_:
    print("  还没有评测结果（训练完后用 run_eval_merge.sbatch 跑）")
