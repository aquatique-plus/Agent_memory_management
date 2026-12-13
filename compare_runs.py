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
print(f"A = {A} (with selector), B = {B} (control)")
for x in (A, B):
    print(f"  {x}: {len(R[x]['rec'])} iterations done")
if not its:
    print("no iteration finished by both yet, nothing to compare.")
    raise SystemExit
print(f"  {len(its)} iterations finished by both (iterations {its[0]}–{its[-1]}), comparing only these")

print("\n== 1 Training curve: F1 on all questions after all 16 sessions, per iteration (training conversations, mean of 8 pathways)")
c = {x: [R[x]["final"][i] for i in its] for x in (A, B)}
s = {x: smooth(c[x]) for x in (A, B)}
for x in (A, B):
    print(f"  {x:14s} {spark(c[x])}  " + " ".join(f"{v:.3f}" for v in c[x]))
d = [a - b for a, b in zip(c[A], c[B])]
print(f"  at iteration {its[0]} neither side has trained yet, gap {d[0]:+.3f}: pure noise, a reference for the noise level")

print("\n== 2 Higher score?")
n = min(5, len(its))
last = {x: c[x][-n:] for x in (A, B)}
gap = mean(last[A]) - mean(last[B])
noise = math.sqrt(sd(last[A]) ** 2 / n + sd(last[B]) ** 2 / n) if n > 1 else float("nan")
print(f"  mean of the last {n} iterations: A {mean(last[A]):.3f}, B {mean(last[B]):.3f}, gap {gap:+.3f} (iteration-to-iteration noise about ±{2 * noise:.3f})")
if len(its) < 5:
    print("  → too few iterations, no conclusion yet")
elif abs(gap) <= 2 * noise:
    print("  → gap within the noise, neither is higher")
else:
    print(f"  → {'A (with selector)' if gap > 0 else 'B (control)'} is higher, but this is one seed and the score is on training conversations")

print("\n== 3 Faster convergence?")
if len(its) < 10:
    print("  fewer than 10 iterations, no judgement yet")
else:
    start = mean([c[A][0], c[B][0]])
    # common target: 80% of the way to the lower plateau, so that both runs reach it
    plateau = min(mean(last[A]), mean(last[B]))
    target = start + 0.8 * (plateau - start)
    if plateau - start < 0.03:
        print(f"  neither side improved much (start {start:.3f}, later {plateau:.3f}), so neither is faster")
    else:
        # reached and kept: from that iteration on the smoothed curve stays above the target
        def first(x):
            for i in range(len(its)):
                if all(v >= target for v in s[x][i:i + 3]):
                    return its[i]
            return None
        fa, fb = first(A), first(B)
        print(f"  common target F1 {target:.3f} (80% of the way from the start to the lower side's later level): A reaches it at iteration {fa}, B at {fb}")
        m = min(len(its), 15)
        ga, gb = mean(c[A][:m]), mean(c[B][:m])
        print(f"  mean F1 of the first {m} iterations (area under the curve): A {ga:.3f}, B {gb:.3f}, gap {ga - gb:+.3f}")
        if fa and fb and abs(fa - fb) <= 2:
            print("  → at most 2 iterations apart, neither is faster")
        elif fa and fb:
            print(f"  → {'A' if fa < fb else 'B'} is faster by about {abs(fa - fb)} iterations (one seed)")
        else:
            print("  → one side did not reach the target stably")
    print("  note: A's first 4 iterations train every session once; selection by V+U starts at iteration 5")

print("\n== 4 Does the selector really choose differently? (it can only help if it does)")
def groups(x, lo=5):
    return [g for i in its if i >= lo for g in R[x]["rec"][i]["allocation"]]
U = R[A]["u"] or R[B]["u"]
if its[-1] < 5:
    print("  iteration 5 not reached yet")
else:
    for name, f in (("V (measured on chosen groups)", lambda g: g.get("v_measured")),
                    ("within-group std", lambda g: sd(g["branch_reward"])),
                    ("U (of chosen groups)", lambda g: U.get((g["conversation_id"], g["session_id"])))):
        va = [v for v in map(f, groups(A)) if v is not None]
        vb = [v for v in map(f, groups(B)) if v is not None]
        if va and vb:
            se = math.sqrt(sd(va) ** 2 / len(va) + sd(vb) ** 2 / len(vb)) if min(len(va), len(vb)) > 1 else float("nan")
            diff = mean(va) - mean(vb)
            print(f"  {name}: A {mean(va):.4f} ({len(va)} groups), B {mean(vb):.4f} ({len(vb)} groups), diff {diff:+.4f} ± {2 * se:.4f}" +
                  ("  → within error" if not abs(diff) > 2 * se else ("  → A higher" if diff > 0 else "  → B higher")))
    print("  the two models train differently, so differences in V and std are not all due to the selection; U depends only on the session and says most about the selection")
    for x in (A, B):
        h = collections.Counter(g["session_id"] for g in groups(x))
        print(f"  {x} times each session was chosen (from iteration 5): {dict(sorted(h.items()))}")

print("\n== 5 Memory behaviour")
for key, name in (("memory/update_share", "UPDATE share"), ("memory/final_bank_size_mean", "memory entries")):
    for x in (A, B):
        v = [R[x]["step"].get(i, {}).get(key) for i in its]
        v = [q for q in v if q is not None]
        if v:
            print(f"  {name} {x:14s} start {v[0]:.3g}, now {mean(v[-3:]):.3g}  {spark(v)}")

print("\n== 6 Test set (7 conversations, 719 questions; answer agent aa_grpo, judge gpt-4o-mini)")
E = f"{o.root}/eval_merge/test_results"
def result(name):
    p, q = f"{E}/{name}.json", f"{E}/{name}_judge.json"
    f1 = json.load(open(p))["metrics"].get("val/acc/locomo") if os.path.exists(p) else None
    ju = json.load(open(q))["summary"]["overall"].get("llm_judge_mean") if os.path.exists(q) else None
    return f1, ju
short = {x: x.replace("merge_", "") for x in (A, B)}
rows = [("base", "base")] + [(f"{short[x]} iteration {k}", f"{short[x]}_step{k}") for k in (10, 20, 30) for x in (A, B)]
any_ = False
for label, name in rows:
    f1, ju = result(name)
    if f1 is not None or ju is not None:
        any_ = True
        print(f"  {label:16s} F1 {100 * f1 if f1 is not None else float('nan'):.1f}  judge {100 * ju if ju is not None else float('nan'):.1f}")
if not any_:
    print("  no evaluation results yet (run run_eval_merge.sbatch after training)")
