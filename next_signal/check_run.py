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
print("\n== Launch arguments")
want = {"max_prompt_length": 28672, "max_response_length": 4096, "max_num_turns": 4,
        "abstract_chunks_per_session": 4, "max_model_len": 32768}
for key, value in want.items():
    got = re.findall(rf"'{key}': (\d+)", text)
    check(str(value) in got, key, f"expected {value}, log {sorted(set(got)) or 'none'}")
m = re.search(r"session allocation: mode=(\w+)", text)
want_mode = a.run.replace("merge_", "").split("_")[0]
check(bool(m) and m[1] == want_mode, "selector", f"expected {want_mode}, log {m[1] if m else None}")
m = re.search(r"\[settings\] (.*)", text)
want = {"REMA_DATE_NORMALIZE": "1", "REMA_SHOW_UPDATE_DATES": "1", "REMA_DEDUP": "1",
        "ANSWER_AGENT_MAX_PROMPT_TOKENS": "12288", "ANSWER_AGENT_MAX_TOKENS": "4096", "ANSWER_MODEL": "gpt-oss-120b"}
got = dict(x.split("=", 1) for x in m[1].split()) if m else {}
for key, value in want.items():
    check(got.get(key) == value, key, f"expected {value}, log {got.get(key)}")

print("\n== Errors")
err = [l for l in text.splitlines() if re.search(r"Traceback|OutOfMemory|out of memory|CUDA error|RuntimeError|slurmstepd: error|CANCELLED", l)]
check(not err, "errors / OOM", f"{len(err)} lines" + (f", e.g. {err[0][-160:]}" if err else ""))
je = text.count("[judge error]")
check(je == 0, "answer agent request failures", f"{je} times", warn=je < 20)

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
print(f"\n== {len(its)} iterations done" + (f" (iterations {its[0]}–{its[-1]})" if its else ""))
if not steps and not its:
    print("no iteration finished yet")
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
    print(f"\n-- iteration {it}")
    # 1 selector / allocation
    conv = collections.defaultdict(list)
    for g in d["allocation"]:
        conv[g["conversation_id"]].append(g)
    ok = all(len(v) == a.per_conv and len({g["session_id"] for g in v}) == a.per_conv for v in conv.values())
    check(ok, "1 4 different sessions per conversation", {c: sorted(g["session_id"] for g in v) for c, v in conv.items()})
    if d.get("allocation_mode") == "random":
        ok = all(abs(g["probability"] - 1 / (a.sessions - i)) < 1e-6
                 for v in conv.values() for i, g in enumerate(sorted(v, key=lambda g: g["rank"])))
        check(ok, "1 random: equal probabilities", "every draw is uniform over the remaining sessions" if ok else "wrong probabilities")
    else:
        ok = all(abs(g["score"] - g["v_part"] - g["u_part"]) < 1e-9 for g in d["allocation"])
        check(ok, "1 score = V + U", " ".join(f"{g['conversation_id'][-2:]}/s{g['session_id']}:V{g['v_part']:+.1f} U{g['u_part']:+.1f} p{g['probability']:.2f}" for g in d["allocation"]))
        if it <= 4:
            check(all(g["first_visit"] for g in d["allocation"]), "1 first 4 iterations: every session trained once", "all first visits" if all(g["first_visit"] for g in d["allocation"]) else "repeats")
    # 2 branches
    check(all(len(g["branch_reward"]) == 4 for g in d["allocation"]), "2 4 rerolls per group", f"{len(d['allocation'])} groups")
    same = n = 0
    for c in conv:
        for root in glob.glob(f"{SNAP}/epoch_{it-1}/{c}/alloc_*"):
            for g in conv[c]:
                banks = [bank(f"{root}/chunk_{g['session_id']}_idx_{i}.json") for i in range(4)]
                if any(b is None for b in banks):
                    continue
                n += 1
                same += len({json.dumps(sorted(x["content"] for x in b)) for b in banks}) < 4
    check(n > 0 and same == 0, "2 the 4 memories all differ", f"{same} of {n} groups have identical ones", warn=n > 0 and same <= n / 4)
    zero = [g for g in d["allocation"] if max(g["branch_reward"]) - min(g["branch_reward"]) < 1e-9]
    zero_hist.append(len(zero) / len(d["allocation"]))
    check(len(zero) <= len(d["allocation"]) / 4, "2 all 4 rewards in a group identical", f"{len(zero)}/{len(d['allocation'])} groups (these groups learn nothing)", warn=True)
    # 3 same questions
    groups = collections.defaultdict(list)
    for r in qa.get(it, []):
        if r["suffix"]:
            groups[(r["conv_id"], r["chunk_id"], r["suffix"])].append(tuple(sorted(q["qa_id"] for q in r["qa"])))
    ok = groups and all(len(v) == 4 and len(set(v)) == 1 for v in groups.values())
    check(ok, "3 the 4 rerolls use the same questions", f"{len(groups)} groups; question counts {sorted(len(v[0]) for v in groups.values())}")
    # 4 reward
    e = 0.0
    for g in d["allocation"]:
        for r, s, p in zip(g["branch_reward"], g["branch_session_qa"], g["branch_previous_qa"]):
            e = max(e, abs(r - (s if p is None else 0.7 * s + 0.3 * p) if s is not None else 0))
    check(e < 1e-6, "4 reward = 0.7×this session + 0.3×earlier", f"max error {e:.1e}")
    if f:
        check(f.get("reasoning_reward/bonus_rate", 0) == 0, "4 no UPDATE bonus", f"bonus_rate {f.get('reasoning_reward/bonus_rate')}")
        gn = f.get("actor/grad_norm", 0)
        check(0 < gn < 5, "4 model is updating", f"grad_norm {gn}, pg_loss {f.get('actor/pg_loss')}, KL {f.get('actor/ppo_kl')}", warn=gn > 0)
    # 5 dates
    final = collections.defaultdict(list)
    for c in conv:
        fs = glob.glob(f"{SNAP}/epoch_{it-1}/{c}/chunk_{a.sessions}_idx_?.json")
        final[c] = [b for b in map(bank, fs) if b]
    entries = [x for v in final.values() for b in v for x in b]
    rel = [x for x in entries if dates.normalize_text(x["content"], dates.parse_session_date(x["last_session_time"]))[1]] if entries else []
    check(bool(entries) and len(rel) <= 0.02 * len(entries), "5 relative dates left in memory", f"{len(rel)}/{len(entries)} entries", warn=bool(entries) and len(rel) <= 0.1 * len(entries))
    dt = [tuple(map(int, x)) for x in re.findall(r"\[date\] facts (\d+) rewritten (\d+) recovered (\d+)", sl)]
    if dt:
        say("INFO", "5 date normalization", "facts %d, converted %d, recovered %d" % tuple(map(sum, zip(*dt))))
    # 6 update dates
    cross = [x for x in entries if x.get("last_session_id") != x.get("first_session_id")]
    wrong = [x for x in cross if not any(h["session_id"] == x["last_session_id"] and h["session_time"] == x["last_session_time"] for h in x.get("mention_history", []))]
    check(not wrong, "6 UPDATE dates come from the session that really updated", f"{len(cross)} cross-session updates, {len(wrong)} mismatched")
    rows = [q for r in qa.get(it, []) if not r["suffix"] for q in r["qa"]]
    shown = [q for q in rows if q.get("updates_shown")]
    check(bool(shown) or not cross, "6 update dates reach the answer agent prompt", f"last_updated in the prompt of {len(shown)}/{len(rows)} questions")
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
    say("INFO", "7 dedup", f"{len(merged)} INSERT merges; {left} same-session near-duplicate pairs left (ignoring those caused by UPDATE)")
    if a.show:
        for x in merged[:5]:
            print("        ", x[:500])
    # 8 lengths
    over = len(re.findall(r"idx=\d+, completion_token_exceeded", sl))
    runs = sum(int(x) for x in re.findall(r"turn 1 of \d+,\s+\d+/(\d+) unfinished", sl))
    check(over <= 0.02 * max(runs, 1), "8 prompt hits 28672", f"{over}/{runs} times (fast: 16.5%)", warn=over <= 0.1 * max(runs, 1))
    ln = [tuple(map(int, x)) for x in re.findall(r"\[length\] generated (\d+) cut (\d+) max_prompt (\d+) max_response (\d+)", sl)]
    if ln:
        cut, gen = sum(x[1] for x in ln), sum(x[0] for x in ln)
        check(cut <= 0.02 * gen, "8 response hits 4096", f"{cut}/{gen} times; longest prompt {max(x[2] for x in ln)}, longest response {max(x[3] for x in ln)}", warn=cut <= 0.1 * gen)
    ap_, ao = sl.count("[answer agent] prompt reached"), sl.count("[answer agent] output reached")
    check(ap_ + ao <= 0.02 * max(sum(len(r["qa"]) for r in qa.get(it, [])), 1), "8 answer agent hits its limits", f"prompt {ap_} times, output {ao} times", warn=True)
    # 9 trend
    if f:
        say("INFO", "9 trends", "UPDATE share %s, memory entries %s, global QA F1 %.3f, within-group std %s, GPU memory %s GB" % (
            f.get("memory/update_share"), f.get("memory/final_bank_size_mean"), d.get("mean_global_qa_reward", 0),
            f.get("allocation/mean_group_std"), f.get("perf/max_memory_allocated_gb")))
    if a.show:
        for x in rel[:3]:
            print("         relative date:", x["last_session_time"], "|", x["content"][:200])
        for x in cross[:3]:
            print("         UPDATE:", x["session_time"], "->", x["last_session_time"], "|", x["content"][:200])

if its:
    print("\n== Whole run")
    say("INFO", "1 times each session was chosen", dict(sorted(hist.items())))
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
        fmt = lambda c: "not enough yet" if c is None else f"{c:+.2f}"
        obs = collections.defaultdict(list)
        for _, g in allg:
            if g.get("v_measured") is not None:
                obs[g["conversation_id"], g["session_id"]].append(g["v_measured"])
        two = [v for v in obs.values() if len(v) >= 2]
        say("INFO", "10 is V stable", f"rank correlation of two successive V of the same session {fmt(corr([v[0] for v in two], [v[1] for v in two]))} ({len(two)} sessions; near 0 = unstable, meaningful only above 0.3)")
        pr = [(g["v_part"], g["v_measured"]) for _, g in allg if not g.get("first_visit") and g.get("v_measured") is not None and g["v_part"]]
        say("INFO", "10 does the score predict", f"rank correlation of the V score before selection and the V measured after {fmt(corr([p[0] for p in pr], [p[1] for p in pr]))} ({len(pr)} groups)")
        first = [g["v_measured"] for _, g in allg if g.get("first_visit") and g.get("v_measured") is not None]
        later = [g["v_measured"] for _, g in allg if not g.get("first_visit") and g.get("v_measured") is not None]
        if first and later:
            say("INFO", "10 V of chosen groups", f"first 4 iterations (≈ average) {sum(first)/len(first):.5f}, chosen by score afterwards {sum(later)/len(later):.5f}")
        up_ = [g["u_part"] for _, g in allg if not g.get("first_visit")]
        if up_:
            say("INFO", "10 U score of chosen groups", f"mean {sum(up_)/len(up_):+.2f} (0 for random)")
        ul = T + "/u_labels.json"
        if os.path.exists(ul):
            S_ = [x for x in json.load(open(ul))["sessions"] if x["shares"]]
            u_ = [x["u"] for x in S_]
            check(len(S_) >= 28, "10 U labels", f"{len(S_)} sessions labelled, mean U {sum(u_)/len(u_):.2f}, range {min(u_):.2f}–{max(u_):.2f}")
            full = [x for x in S_ if len(x["shares"]) >= 2]
            say("INFO", "10 is U stable", f"rank correlation of the two labellings {fmt(corr([x['shares'][0] for x in full], [x['shares'][1] for x in full]))}; correlation with session position {fmt(corr([x['session_id'] for x in S_], u_))} (position effect removed for scoring)")
            if a.show:
                for x in sorted(S_, key=lambda x: -x["u"])[:3]:
                    print("        ", x["conversation_id"], x["session_id"], f"U={x['u']:.2f}", [(f["fact"][:90], f["label"], f["earlier"]) for f in x["labels"][0] if f["label"] in ("change", "advance")][:4])
    say("INFO", "9 global QA F1", " ".join(f"{metrics[i]['mean_global_qa_reward']:.3f}" for i in its))
    up = [re.search(r"memory/update_share:([0-9.]+)", slices.get(i, "")) for i in its]
    say("INFO", "9 UPDATE share", " ".join(m[1] if m else "?" for m in up))
    if len(its) >= 5 and all(up[-3:]) and all(float(m[1]) < 0.02 for m in up[-3:]):
        say("WARN", "9 UPDATE vanishing", "below 2% in the last 3 iterations (the same old problem as fast)")
    ck = sorted(glob.glob(f"{S}/checkpoints/verl_examples/{a.run}/global_step_*"), key=lambda p: int(p.rsplit("_", 1)[1]))
    say("INFO", "9 checkpoint", [os.path.basename(x) for x in ck])
print("\ntotal:", dict(bad))
if a.show:
    ps = jsonl(T + "/qa_scores.jsonl.prompts")
    if ps:
        x = max(ps[-8:], key=lambda x: x["prompt"].count('"last_updated":'))
        print("\n== One real prompt (for manual inspection)\n", x["prompt"][:3500], "\n...\ngold answer:", x["gold_answer"], "| response:", (x["response"] or "")[-200:], "| F1", x["question_score"])
