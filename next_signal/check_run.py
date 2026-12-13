#!/usr/bin/env python3
"""Check a running (or finished) merged run against CHECKLIST.md. Read-only, no GPU, no API.

    python3 check_run.py merge_vu                # every finished iteration
    python3 check_run.py merge_vu --last 2       # only the newest two
    python3 check_run.py merge_vu --show         # also print examples to read by hand

PASS / FAIL: must hold.  WARN: look at it.  INFO: numbers to follow.
"""
import argparse, collections, glob, importlib.util, json, os, re

P = os.path.dirname(os.path.abspath(__file__))
S = "/nfs/roberts/scratch/cpsc4880/cpsc4880_hw627/memory2"
U = P + "/src/src/verl/verl/rema_trainer/memory/utils/"


def load(name):
    spec = importlib.util.spec_from_file_location(name, U + name + ".py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


dates, dup = load("date_normalizer"), load("near_duplicate")
ap = argparse.ArgumentParser()
ap.add_argument("run"), ap.add_argument("--last", type=int, default=0)
ap.add_argument("--show", action="store_true")
ap.add_argument("--log", help="slurm log (default: newest of this run)")
ap.add_argument("--sessions", type=int, default=16), ap.add_argument("--per-conv", type=int, default=4)
a = ap.parse_args()
bad = collections.Counter()


def say(kind, name, text):
    bad[kind] += 1
    print(f"  [{kind}] {name}: {text}")


def check(ok, name, text, warn=False):
    say("PASS" if ok else ("WARN" if warn else "FAIL"), name, text)


def jsonl(path):
    if not os.path.exists(path):
        return []
    out = []
    for line in open(path, errors="ignore"):
        try:
            out.append(json.loads(line))
        except ValueError:
            pass  # the line being written right now
    return out


T = f"{S}/test-outputs/{a.run}"
SNAP = f"{S}/memory_snapshots_{a.run}"
log = a.log
if not log:
    cands = [f for f in glob.glob(P + "/logs/slurm_*.out")
             if f"trainer.experiment_name={a.run}" in open(f, errors="ignore").read(200000)
             or f"'experiment_name': '{a.run}'" in open(f, errors="ignore").read()]
    log = max(cands, key=os.path.getmtime) if cands else None
text = open(log, errors="ignore").read() if log else ""
print(f"run {a.run}\nlog {log}")

# ---- whole run -------------------------------------------------------------
print("\n== 启动参数")
want = {"max_prompt_length": 28672, "max_response_length": 4096, "max_num_turns": 4,
        "abstract_chunks_per_session": 4, "max_model_len": 32768}
for key, value in want.items():
    got = re.findall(rf"'{key}': (\d+)", text)
    check(str(value) in got, key, f"期望 {value}，日志 {sorted(set(got)) or '没有'}")
m = re.search(r"session allocation: mode=(\w+)", text)
want_mode = a.run.replace("merge_", "").split("_")[0]
check(bool(m) and m[1] == want_mode, "selector", f"期望 {want_mode}，日志 {m[1] if m else None}")
m = re.search(r"\[settings\] (.*)", text)
want = {"REMA_DATE_NORMALIZE": "1", "REMA_SHOW_UPDATE_DATES": "1", "REMA_DEDUP": "1",
        "ANSWER_AGENT_MAX_PROMPT_TOKENS": "12288", "ANSWER_AGENT_MAX_TOKENS": "4096", "ANSWER_MODEL": "gpt-oss-120b"}
got = dict(x.split("=", 1) for x in m[1].split()) if m else {}
for key, value in want.items():
    check(got.get(key) == value, key, f"期望 {value}，日志 {got.get(key)}")

print("\n== 报错")
err = [l for l in text.splitlines() if re.search(r"Traceback|OutOfMemory|out of memory|CUDA error|RuntimeError|slurmstepd: error|CANCELLED", l)]
check(not err, "报错/爆显存", f"{len(err)} 行" + (f"，例如 {err[0][-160:]}" if err else ""))
je = text.count("[judge error]")
check(je == 0, "answer agent 请求失败", f"{je} 次", warn=je < 20)

# per-iteration slices of the log
steps = [(int(x[1]), x.end(), x.start()) for x in re.finditer(r"step:(\d+) - reasoning_reward", text)]
slices, prev = {}, 0
for n, end, start in steps:
    slices[n], prev = text[prev:text.find("\n", end) + 1], text.find("\n", end) + 1
metrics = {}
for d in jsonl(T + "/selector_metrics.jsonl"):
    metrics[d["iteration"]] = d
qa = collections.defaultdict(list)
for d in jsonl(T + "/qa_scores.jsonl"):
    qa[d["epoch"] + 1].append(d)

its = sorted(metrics)
print(f"\n== 已完成 {len(its)} 轮" + (f"（第 {its[0]}–{its[-1]} 轮）" if its else ""))
if not steps and not its:
    print("还没有跑完一轮")
hist = collections.Counter()
for it in its:
    for g in metrics[it]["allocation"]:
        hist[g["session_id"]] += 1
zero_hist = []


def bank(path):
    try:
        j = json.load(open(path))
    except (OSError, ValueError):
        return None
    m = j if isinstance(j, list) else j.get("memories")
    return m if isinstance(m, list) else None


for it in (its[-a.last:] if a.last else its):
    d, sl = metrics[it], slices.get(it, "")
    f = {k: float(v) for k, v in re.findall(r"([a-z_]+/[a-z_0-9]+):(-?[0-9.]+|nan|inf)", sl[sl.rfind("step:"):])} if sl else {}
    print(f"\n-- 第 {it} 轮")
    # 1 selector / allocation
    conv = collections.defaultdict(list)
    for g in d["allocation"]:
        conv[g["conversation_id"]].append(g)
    ok = all(len(v) == a.per_conv and len({g["session_id"] for g in v}) == a.per_conv for v in conv.values())
    check(ok, "1 每段对话选 4 个不同 session", {c: sorted(g["session_id"] for g in v) for c, v in conv.items()})
    if d.get("allocation_mode") == "random":
        ok = all(abs(g["probability"] - 1 / (a.sessions - i)) < 1e-6
                 for v in conv.values() for i, g in enumerate(sorted(v, key=lambda g: g["rank"])))
        check(ok, "1 random 的概率相等", "每次抽样都是剩余 session 均匀抽" if ok else "概率不对")
    else:
        ok = all(abs(g["score"] - g["v_part"] - g["u_part"]) < 1e-9 for g in d["allocation"])
        check(ok, "1 分数 = V + U", " ".join(f"{g['conversation_id'][-2:]}/s{g['session_id']}:V{g['v_part']:+.1f} U{g['u_part']:+.1f} p{g['probability']:.2f}" for g in d["allocation"]))
        if it <= 4:
            check(all(g["first_visit"] for g in d["allocation"]), "1 前 4 轮每个 session 各练一次", "都是第一次" if all(g["first_visit"] for g in d["allocation"]) else "有重复")
    # 2 branches
    check(all(len(g["branch_reward"]) == 4 for g in d["allocation"]), "2 每组 4 次重练", f"{len(d['allocation'])} 组")
    same = n = 0
    for c in conv:
        for root in glob.glob(f"{SNAP}/epoch_{it-1}/{c}/alloc_*"):
            for g in conv[c]:
                banks = [bank(f"{root}/chunk_{g['session_id']}_idx_{i}.json") for i in range(4)]
                if any(b is None for b in banks):
                    continue
                n += 1
                same += len({json.dumps(sorted(x["content"] for x in b)) for b in banks}) < 4
    check(n > 0 and same == 0, "2 4 份记忆互不相同", f"{n} 组里 {same} 组有相同的", warn=n > 0 and same <= n / 4)
    zero = [g for g in d["allocation"] if max(g["branch_reward"]) - min(g["branch_reward"]) < 1e-9]
    zero_hist.append(len(zero) / len(d["allocation"]))
    check(len(zero) <= len(d["allocation"]) / 4, "2 组内 4 个 reward 完全一样", f"{len(zero)}/{len(d['allocation'])} 组（这些组学不到东西）", warn=True)
    # 3 same questions
    groups = collections.defaultdict(list)
    for r in qa.get(it, []):
        if r["suffix"]:
            groups[(r["conv_id"], r["chunk_id"], r["suffix"])].append(tuple(sorted(q["qa_id"] for q in r["qa"])))
    ok = groups and all(len(v) == 4 and len(set(v)) == 1 for v in groups.values())
    check(ok, "3 4 次重练用同一套题", f"{len(groups)} 组；题数 {sorted(len(v[0]) for v in groups.values())}")
    # 4 reward
    e = 0.0
    for g in d["allocation"]:
        for r, s, p in zip(g["branch_reward"], g["branch_session_qa"], g["branch_previous_qa"]):
            e = max(e, abs(r - (s if p is None else 0.7 * s + 0.3 * p) if s is not None else 0))
    check(e < 1e-6, "4 reward = 0.7×本 session + 0.3×之前", f"最大误差 {e:.1e}")
    if f:
        check(f.get("reasoning_reward/bonus_rate", 0) == 0, "4 没有 UPDATE 奖励", f"bonus_rate {f.get('reasoning_reward/bonus_rate')}")
        gn = f.get("actor/grad_norm", 0)
        check(0 < gn < 5, "4 模型在更新", f"grad_norm {gn}，pg_loss {f.get('actor/pg_loss')}，KL {f.get('actor/ppo_kl')}", warn=gn > 0)
    # 5 dates
    final = collections.defaultdict(list)
    for c in conv:
        fs = glob.glob(f"{SNAP}/epoch_{it-1}/{c}/chunk_{a.sessions}_idx_?.json")
        final[c] = [b for b in map(bank, fs) if b]
    entries = [x for v in final.values() for b in v for x in b]
    rel = [x for x in entries if dates.normalize_text(x["content"], dates.parse_session_date(x["last_session_time"]))[1]] if entries else []
    check(bool(entries) and len(rel) <= 0.02 * len(entries), "5 记忆里残留的相对日期", f"{len(rel)}/{len(entries)} 条", warn=bool(entries) and len(rel) <= 0.1 * len(entries))
    dt = [tuple(map(int, x)) for x in re.findall(r"\[date\] facts (\d+) rewritten (\d+) recovered (\d+)", sl)]
    if dt:
        say("INFO", "5 日期换算", "事实 %d，换算 %d，找回 %d" % tuple(map(sum, zip(*dt))))
    # 6 update dates
    cross = [x for x in entries if x.get("last_session_id") != x.get("first_session_id")]
    wrong = [x for x in cross if not any(h["session_id"] == x["last_session_id"] and h["session_time"] == x["last_session_time"] for h in x.get("mention_history", []))]
    check(not wrong, "6 UPDATE 日期来自真正更新的 session", f"跨 session 更新 {len(cross)} 条，对不上 {len(wrong)} 条")
    rows = [q for r in qa.get(it, []) if not r["suffix"] for q in r["qa"]]
    shown = [q for q in rows if q.get("updates_shown")]
    check(bool(shown) or not cross, "6 更新日期进了 answer agent 的 prompt", f"{len(shown)}/{len(rows)} 道题的 prompt 里有 last_updated")
    # 7 dedup
    merged = re.findall(r"\[dedup\] (.*)", sl)
    left = 0
    for v in final.values():
        for b in v:
            for i, x in enumerate(b):
                for y in b[i + 1:]:
                    if x["speaker"] == y["speaker"] and x.get("first_session_id") == y.get("first_session_id") and (
                            dup.contained(x["content"], y["content"]) or dup.contained(y["content"], x["content"])):
                        left += 1
    say("INFO", "7 去重", f"INSERT 合并 {len(merged)} 次；最终还剩同 session 近似重复 {left} 对（UPDATE 造成的不管）")
    if a.show:
        for x in merged[:5]:
            print("        ", x[:500])
    # 8 lengths
    over = len(re.findall(r"idx=\d+, completion_token_exceeded", sl))
    runs = sum(int(x) for x in re.findall(r"turn 1 of \d+,\s+\d+/(\d+) unfinished", sl))
    check(over <= 0.02 * max(runs, 1), "8 prompt 撞 28672", f"{over}/{runs} 次（fast 是 16.5%）", warn=over <= 0.1 * max(runs, 1))
    ln = [tuple(map(int, x)) for x in re.findall(r"\[length\] generated (\d+) cut (\d+) max_prompt (\d+) max_response (\d+)", sl)]
    if ln:
        cut, gen = sum(x[1] for x in ln), sum(x[0] for x in ln)
        check(cut <= 0.02 * gen, "8 response 撞 4096", f"{cut}/{gen} 次；最长 prompt {max(x[2] for x in ln)}，最长 response {max(x[3] for x in ln)}", warn=cut <= 0.1 * gen)
    ap_, ao = sl.count("[answer agent] prompt reached"), sl.count("[answer agent] output reached")
    check(ap_ + ao <= 0.02 * max(sum(len(r["qa"]) for r in qa.get(it, [])), 1), "8 answer agent 撞上限", f"prompt {ap_} 次，输出 {ao} 次", warn=True)
    # 9 trend
    if f:
        say("INFO", "9 趋势", "UPDATE 占比 %s，记忆条数 %s，全局 QA F1 %.3f，组内标准差 %s，显存 %s GB" % (
            f.get("memory/update_share"), f.get("memory/final_bank_size_mean"), d.get("mean_global_qa_reward", 0),
            f.get("allocation/mean_group_std"), f.get("perf/max_memory_allocated_gb")))
    if a.show:
        for x in rel[:3]:
            print("         相对日期:", x["last_session_time"], "|", x["content"][:200])
        for x in cross[:3]:
            print("         UPDATE:", x["session_time"], "->", x["last_session_time"], "|", x["content"][:200])

if its:
    print("\n== 整个 run")
    say("INFO", "1 每个 session 被选次数", dict(sorted(hist.items())))
    allg = [(i, g) for i in its for g in metrics[i]["allocation"]]
    if any("v_part" in g for _, g in allg):
        def rank(x):
            o = sorted(range(len(x)), key=lambda i: x[i]); r = [0.0] * len(x); i = 0
            while i < len(o):
                j = i
                while j + 1 < len(o) and x[o[j + 1]] == x[o[i]]:
                    j += 1
                for k in range(i, j + 1):
                    r[o[k]] = (i + j) / 2
                i = j + 1
            return r
        def corr(x, y):
            if len(x) < 3:
                return None
            x, y = rank(x), rank(y); mx, my = sum(x) / len(x), sum(y) / len(y)
            d_ = (sum((a_ - mx) ** 2 for a_ in x) * sum((b_ - my) ** 2 for b_ in y)) ** .5
            return sum((a_ - mx) * (b_ - my) for a_, b_ in zip(x, y)) / d_ if d_ else None
        fmt = lambda c: "还不够" if c is None else f"{c:+.2f}"
        obs = collections.defaultdict(list)
        for _, g in allg:
            if g.get("v_measured") is not None:
                obs[g["conversation_id"], g["session_id"]].append(g["v_measured"])
        two = [v for v in obs.values() if len(v) >= 2]
        say("INFO", "10 V 稳不稳", f"同一 session 先后两次 V 的排名相关 {fmt(corr([v[0] for v in two], [v[1] for v in two]))}（{len(two)} 个 session；接近 0 = 不稳，大于 0.3 才算有意义）")
        pr = [(g["v_part"], g["v_measured"]) for _, g in allg if not g.get("first_visit") and g.get("v_measured") is not None and g["v_part"]]
        say("INFO", "10 打分预测得准吗", f"选之前的 V 分和选之后测到的 V 的排名相关 {fmt(corr([p[0] for p in pr], [p[1] for p in pr]))}（{len(pr)} 组）")
        first = [g["v_measured"] for _, g in allg if g.get("first_visit") and g.get("v_measured") is not None]
        later = [g["v_measured"] for _, g in allg if not g.get("first_visit") and g.get("v_measured") is not None]
        if first and later:
            say("INFO", "10 选中组的 V", f"前 4 轮（相当于平均）{sum(first)/len(first):.5f}，之后按分数选 {sum(later)/len(later):.5f}")
        up_ = [g["u_part"] for _, g in allg if not g.get("first_visit")]
        if up_:
            say("INFO", "10 选中组的 U 分", f"平均 {sum(up_)/len(up_):+.2f}（随机选是 0）")
        ul = T + "/u_labels.json"
        if os.path.exists(ul):
            S_ = [x for x in json.load(open(ul))["sessions"] if x["shares"]]
            u_ = [x["u"] for x in S_]
            check(len(S_) >= 28, "10 U 标注", f"{len(S_)} 个 session 有标注，U 平均 {sum(u_)/len(u_):.2f}，范围 {min(u_):.2f}–{max(u_):.2f}")
            full = [x for x in S_ if len(x["shares"]) >= 2]
            say("INFO", "10 U 稳不稳", f"两次标注的排名相关 {fmt(corr([x['shares'][0] for x in full], [x['shares'][1] for x in full]))}；和 session 位置的相关 {fmt(corr([x['session_id'] for x in S_], u_))}（打分时已去掉位置影响）")
            if a.show:
                for x in sorted(S_, key=lambda x: -x["u"])[:3]:
                    print("        ", x["conversation_id"], x["session_id"], f"U={x['u']:.2f}", [(f["fact"][:90], f["label"], f["earlier"]) for f in x["labels"][0] if f["label"] in ("change", "advance")][:4])
    say("INFO", "9 全局 QA F1", " ".join(f"{metrics[i]['mean_global_qa_reward']:.3f}" for i in its))
    up = [re.search(r"memory/update_share:([0-9.]+)", slices.get(i, "")) for i in its]
    say("INFO", "9 UPDATE 占比", " ".join(m[1] if m else "?" for m in up))
    if len(its) >= 5 and all(up[-3:]) and all(float(m[1]) < 0.02 for m in up[-3:]):
        say("WARN", "9 UPDATE 消失", "最近 3 轮都低于 2%（和 fast 一样的老问题）")
    ck = sorted(glob.glob(f"{S}/checkpoints/verl_examples/{a.run}/global_step_*"), key=lambda p: int(p.rsplit("_", 1)[1]))
    say("INFO", "9 checkpoint", [os.path.basename(x) for x in ck])
print("\n合计:", dict(bad))
if a.show:
    ps = jsonl(T + "/qa_scores.jsonl.prompts")
    if ps:
        x = max(ps[-8:], key=lambda x: x["prompt"].count('"last_updated":'))
        print("\n== 一条真实 prompt（供人工看）\n", x["prompt"][:3500], "\n...\n答案:", x["gold_answer"], "| 回答:", (x["response"] or "")[-200:], "| F1", x["question_score"])
