"""Re-ask test (2026-12-07): do B10's answer-side errors with the evidence in the prompt come from
clutter (speech-act entries) or from missing association (entries not tied to their event)?
Same B10 banks (topicfact_ftrew_bgprev_guard step10) and the same retrieval as the eval
(topic_time.select_entries, k_time 15 / k_notime 30, sim >= 0.1). Variants:
  base          the eval's prompt, re-asked now (answer-agent noise reference)
  noact         base minus every speech-act entry (topic_time.is_speech_act); slots not refilled
  grp_noact     noact, entries grouped into events: entries of one session whose turns are <= --local apart are linked
                (union-find, both speakers); groups chronological, entries in conversation order
                (qa_topic_time_grouped.txt: identical instructions, CONTEXT explains the groups)
  grpsem_noact  grp_noact + cross-entry link when cos(fact, fact) >= --sem (same event across sessions)
  grpx          (2026-12-07, user: speech-act entries are useful, keep them) = grpx_noact without removing any
                speech-act entry (neither retrieved nor added): eval retrieval + preceding-turn context, grouped
  grpx_noact    grp_noact + for the top --x_top entries, up to --x_max non-speech-act bank entries from the same
                session and the --local preceding turns are added (context the extractor wrote but retrieval missed)
noact vs base = clutter; grp_noact vs noact = grouping/format; grpsem / grpx vs grp_noact = cross-session links /
local context. Subsets: AA17 (the 17 'question/label' errors re-read as answer side, topic-time-memory.md 12-07),
A4 (16 'picked a distractor'), Wctx (W2 coref + W1s caption + W3 time, 23), B10 wrong (125), all.
Usage:
  python regroup_replay.py --out DIR --dry            # prompt diagnostics only (CPU, embedding cache)
  python regroup_replay.py --out DIR                  # answer (needs the answer agent: regroup_replay.sbatch)
  python regroup_replay.py --out DIR --summarize      # after score_<variant>.json exist: paired tables
"""
import argparse, json, re, sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H))
import single_hop_errors as she  # noqa: E402
from single_hop_errors import tt  # noqa: E402
from verl.rema_trainer.memory.utils import qa_prompt_generator as qpg  # noqa: E402

RUN = "test8_insertonly_topicfact_ftrew_bgprev_guard_oss120b_20261202_235146"
SIM = 0.1
ALL_VARIANTS = ["base", "noact", "grp_noact", "grpsem_noact", "grpx_noact", "grpx"]
GROUPED_TMPL = (H / "qa_topic_time_grouped.txt").read_text()
# the 17 B10 'question/label' errors that were re-read as answer side (evidence in the prompt)
AA17_Q = ["What painting did Evan share with Sam in October?", "What food did Sam share a photo of on 19 August, 2023?",
          "In what activity did Maria and her church friends participate in July 2023?",
          "When did Dave start his car maintenance shop?", "What fun activity did Evan mention doing in July 2023?",
          "What specific location in Tokyo does Calvin mention being excited to explore?",
          "What does Dave do when he feels his creativity is frozen?",
          "What is the toughest part of car restoration according to Dave?",
          "Does John live close to a beach or the mountains?", "What Console does Nate own?",
          "In light of the health and dietary changes discussed, what would be an appropriate gift",
          "What might John's degree be in?", "What does Melanie do with her family on hikes?",
          "What kind of art does Caroline make?", "What things has Nate reccomended to Joanna?",
          "Which band was Dave's favorite at the music festival in April 2023?",
          "What dish did Sam make on 18 August, 2023 that turned out flavorful?"]

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--dry", action="store_true")
ap.add_argument("--summarize", action="store_true")
ap.add_argument("--workers", type=int, default=64)
ap.add_argument("--variants", default=",".join(ALL_VARIANTS))
ap.add_argument("--local", type=int, default=2, help="max turn distance for a same-session link / expansion")
ap.add_argument("--sem", type=float, default=0.85, help="fact cosine for a grpsem link")
ap.add_argument("--x_top", type=int, default=10)
ap.add_argument("--x_max", type=int, default=15)
ap.add_argument("--run", default=RUN, help="eval run tag: qa_dumps/<run>/ (banks + dump) and results/<run>.json")
args = ap.parse_args()
VARIANTS = args.variants.split(",")
RUN = args.run
OUT = Path(args.out)

W = json.load(open(H / "B10_wrong_manual.json"))
AA17 = {k for k in W if any(k.split("|")[1].startswith(q) for q in AA17_Q)}
assert len(AA17) == 17, sorted(AA17)
SUBSETS = {"AA17": lambda k: k in AA17,
           "A4": lambda k: W.get(k, {}).get("label") == "A4",
           "Wctx": lambda k: W.get(k, {}).get("label") in ("W2", "W1s", "W3"),
           "B10 wrong": lambda k: k in W,
           "all": lambda k: True}


def key_of(x):
    return "|".join((x["conv_id"], x["question"], str(x.get("gold_answer"))))


# ------------------------------------------------------------------------------------------------ summarize
if args.summarize:
    from scipy.stats import binomtest

    def scores(p):
        its = json.load(open(p))["items"]
        c = defaultdict(int)
        for x in its:
            c[key_of(x)] += 1
        return {key_of(x): x["llm_score"] == 1 for x in its if c[key_of(x)] == 1}
    S = {"B10eval": scores(she.S / "results" / f"{RUN}.json")}
    S.update({v: scores(OUT / f"score_{v}.json") for v in VARIANTS if (OUT / f"score_{v}.json").exists()})
    common = set.intersection(*(set(s) for s in S.values()))
    names = list(S)
    print(f"[regroup] judge accuracy, n = unique keys in every run ({len(common)})")
    print(f"{'subset':10s} {'n':>5s} " + " ".join(f"{n:>13s}" for n in names))
    for sn, f in SUBSETS.items():
        ks = [k for k in common if f(k)]
        print(f"{sn:10s} {len(ks):5d} " + " ".join(f"{np.mean([S[n][k] for k in ks]):13.3f}" for n in names))
    pairs = [("base", v) for v in VARIANTS if v != "base"] + [("noact", v) for v in VARIANTS if v.startswith("grp")]
    pairs += [("grp_noact", v) for v in ("grpsem_noact", "grpx_noact")]
    print("\n[regroup] paired fixed/broke (exact two-sided binomial p)")
    for a, b in pairs:
        if a not in S or b not in S:
            continue
        cells = []
        for sn, f in SUBSETS.items():
            ks = [k for k in common if f(k)]
            fx = sum(S[b][k] and not S[a][k] for k in ks); br = sum(S[a][k] and not S[b][k] for k in ks)
            p = binomtest(fx, fx + br).pvalue if fx + br else 1.0
            cells.append(f"{sn} +{fx}/-{br} p={p:.3f}")
        print(f"  {a:>10s} -> {b:13s} " + " | ".join(cells))
    sys.exit(0)

# ------------------------------------------------------------------------------------------------ prompts
items, dump, banks = she.load("B10", RUN)


class LiveMemory(she.CachedMemory):
    """CachedMemory, but a text missing from the cache is embedded via OpenAI and written to the cache
    (2026-12-07: the test questions' embeddings are gone from workspace/embedding_cache; a zero vector would
    silently retrieve nothing)."""
    _real = None

    def _get_embedding(self, t):
        v = she.emb(t)
        if v is None:
            if LiveMemory._real is None:
                from verl.rema_trainer.memory.memory_core.memory import Memory
                LiveMemory._real = Memory(cache_dir=str(she.CACHE))
            v = LiveMemory._real._get_embedding(t)
        return v


mems = {c: LiveMemory(ms) for c, ms in banks.items()}
POS_RE = re.compile(r"D(\d+):(\d+)")


def positions(e):
    return [(int(m.group(1)), int(m.group(2))) for d in e.get("dia_ids", []) for m in [POS_RE.fullmatch(d.strip())] if m]


def near(pa, pb, back_only=False):
    for s1, t1 in pa:
        for s2, t2 in pb:
            if s1 == s2 and (0 <= t1 - t2 <= args.local if back_only else abs(t1 - t2) <= args.local):
                return True
    return False


def time_key(e):
    return ((e.get("time_ivs") or [[e.get("session_time") or ""]])[0][0], qpg._temporal_group_key(e.get("session_id")))


def conv_key(e):
    p = positions(e)
    return min(p) if p else (10**6, 0)


def expand(mem, hits, speakers, keep_act=False):
    """Add up to x_max entries (speech-act entries only if keep_act) from the same session and the `local` preceding
    turns of the top x_top hits."""
    have = {e["memory_id"] for e, _ in hits}
    pool = [m for m in mem.memories if m.get("speaker") in speakers and m["memory_id"] not in have
            and (keep_act or not tt.is_speech_act(m.get("topic")))]
    added = []
    for e, _ in sorted(hits, key=lambda h: -h[1])[:args.x_top]:
        pe = positions(e)
        for m in pool:
            if len(added) >= args.x_max:
                break
            if m["memory_id"] not in have and near(pe, positions(m), back_only=True):
                have.add(m["memory_id"]); added.append((m, 0.0))
    return hits + added, len(added)


def group(mem, es, sem):
    n = len(es)
    par = list(range(n))

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]; i = par[i]
        return i
    pos = [positions(e) for e in es]
    S = tt._vectors(mem, es, "fact") @ tt._vectors(mem, es, "fact").T if sem and n else None
    for i in range(n):
        for j in range(i + 1, n):
            if near(pos[i], pos[j]) or (S is not None and S[i, j] >= sem):
                par[find(i)] = find(j)
    gs = defaultdict(list)
    for i in range(n):
        gs[find(i)].append(es[i])
    gs = [sorted(g, key=conv_key) for g in gs.values()]
    return sorted(gs, key=lambda g: min(time_key(e) for e in g))


def build(mem, r, v):
    s1, s2 = r["speakers"][0], r["speakers"][1]
    if v == "base":
        p, d1, d2, cont = qpg.generate_qa_prompt_topic_time(mem, s1, s2, r["question"], similarity_threshold=SIM,
                                                            return_contents=True)
        return p, set(d1) | set(d2), len(cont), dict(groups=len(cont), gmax=1, added=0, act=0)
    hits, _ = tt.select_entries(mem, [s1, s2], r["question"], k_time=15, k_notime=30, min_sim=SIM)
    kept = hits if v == "grpx" else [h for h in hits if not tt.is_speech_act(h[0].get("topic"))]
    info = dict(act=len(hits) - len(kept), added=0)
    if v == "noact":
        orig = tt.select_entries
        tt.select_entries = lambda *a, **kw: (kept, {"mode": "x"})  # the prompt builder imports it at call time
        try:
            p, d1, d2, cont = qpg.generate_qa_prompt_topic_time(mem, s1, s2, r["question"], similarity_threshold=SIM,
                                                                return_contents=True)
        finally:
            tt.select_entries = orig
        return p, set(d1) | set(d2), len(cont), dict(info, groups=len(cont), gmax=1)
    if v in ("grpx_noact", "grpx"):
        kept, info["added"] = expand(mem, kept, [s1, s2], keep_act=(v == "grpx"))
    gs = group(mem, [e for e, _ in kept], args.sem if v == "grpsem_noact" else None)
    payload = [{"event": i, "memories": [{"speaker": e["speaker"], "time": e.get("time") or e.get("session_time"),
                                          "topic": e.get("topic"), "content": tt.render_content(e)} for e in g]}
               for i, g in enumerate(gs, 1)]
    p = (GROUPED_TMPL.replace("{{speaker_1}}", s1).replace("{{speaker_2}}", s2)
         .replace("{{grouped_memories}}", json.dumps(payload, indent=2)).replace("{{question}}", r["question"]))
    ids = {d for e, _ in kept for d in e.get("dia_ids", [])}
    return p, ids, len(kept), dict(info, groups=len(gs), gmax=max((len(g) for g in gs), default=0))


jobs = []
for it in items:
    r = dump[(it["conv_id"], it["qa_idx"])]
    mem = mems[it["conv_id"]]
    b = {v: build(mem, r, v) for v in VARIANTS}
    jobs.append(dict(it=it, r=r, key=key_of(it),
                     prompts={v: x[0] for v, x in b.items()}, ids={v: x[1] for v, x in b.items()},
                     n={v: x[2] for v, x in b.items()}, info={v: x[3] for v, x in b.items()}))

print(f"[regroup] run={RUN} questions={len(jobs)} embedding cache {dict(she.MISS)} local={args.local} sem={args.sem}")
print("cells: all evidence in prompt / mean entries / mean groups / mean largest group / mean added")
print(f"{'subset':10s} {'n':>5s} " + " ".join(f"{v:>34s}" for v in VARIANTS))
for sn, f in SUBSETS.items():
    js = [j for j in jobs if f(j["key"])]
    cells = [f"{np.mean([set(j['r'].get('evidence') or []) <= j['ids'][v] for j in js]):6.1%} /{np.mean([j['n'][v] for j in js]):5.1f}"
             f" /{np.mean([j['info'][v]['groups'] for j in js]):5.1f} /{np.mean([j['info'][v]['gmax'] for j in js]):4.1f}"
             f" /{np.mean([j['info'][v]['added'] for j in js]):4.1f}" for v in VARIANTS]
    print(f"{sn:10s} {len(js):5d} " + " ".join(f"{c:>34s}" for c in cells))
print(f"[regroup] mean speech-act entries dropped: {np.mean([j['info'][VARIANTS[-1]]['act'] for j in jobs]):.1f}")
if args.dry:
    OUT.mkdir(parents=True, exist_ok=True)
    ex = next(j for j in jobs if j["key"] in AA17)
    for v in VARIANTS:
        (OUT / f"example_{v}.txt").write_text(ex["prompts"][v])
    print(f"[regroup] example prompts ({ex['key']}) -> {OUT}/example_*.txt")
    sys.exit(0)

from verl.rema_trainer.memory.judge_llm import judge_with_llm  # noqa: E402
from verl.rema_trainer.memory.utils.parse_response import extract_answer_from_text  # noqa: E402
from verl.workers.reward_manager.rema import compute_f1, compute_bleu  # noqa: E402


def ask(p):
    resp = judge_with_llm(p)
    return resp, extract_answer_from_text(resp)


uniq = sorted({p for j in jobs for p in j["prompts"].values()})
with ThreadPoolExecutor(args.workers) as ex:
    ans = dict(zip(uniq, ex.map(ask, uniq)))
print(f"[regroup] answered {len(uniq)} unique prompts, empty={sum(not a[1] for a in ans.values())}")
for v in VARIANTS:
    d = OUT / v / "test/step_unknown"
    d.mkdir(parents=True, exist_ok=True)
    by_file = defaultdict(list)
    for j in jobs:
        r = j["r"]
        resp, pred = ans[j["prompts"][v]]
        rec = {k: x for k, x in r.items() if k not in ("predicted_answer", "response", "f1", "bleu")}
        rec.update(predicted_answer=pred, response=resp, f1=compute_f1(pred, str(r["gold_answer"])),
                   bleu=compute_bleu(pred, str(r["gold_answer"])), orig_predicted_answer=r["predicted_answer"],
                   replay_info={"variant": v, "n_entries": j["n"][v], **j["info"][v],
                                "same_prompt_as_base": j["prompts"][v] == j["prompts"]["base"] if "base" in j["prompts"] else None})
        by_file[f"convconv-{r['conv_id']}_chunk{r['chunk_id']}_epoch{r['epoch']}_idx{r['index_in_batch']}.jsonl"].append(rec)
    for fn, rs in by_file.items():
        with open(d / fn, "w") as f:
            f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in rs)
    print(f"[regroup] wrote {v}")
