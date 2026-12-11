"""Paired comparison of topic/time evals vs orig 16sess joint + single-hop error taxonomy (2026-12-02).

1. Paired test per category on (conv, question, gold) keys that are unique in every run: fixed / broke, exact
   two-sided binomial (McNemar) p.
2. Single-hop wrong answers of each run, classified by replaying that run's QA retrieval offline from the embedding
   cache (orig: top 30 per speaker by question vs content, sim >= 0.1; topic/time: topic_time.select_entries,
   k_time 15 / k_notime 30, sim >= 0.1, as in the eval):
     A not stored         no bank entry carries an evidence dia_id
     B not retrieved      stored, but no retrieved entry carries an evidence dia_id
     C detail lost        retrieved, gold words are in the source turns but not in the retrieved evidence entries
     D answer side        retrieved and gold words kept (or gold not literal in the source either)
Usage: python single_hop_errors.py [out.json]
"""
import glob, hashlib, json, re, sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import binomtest

ROOT = Path("/nfs/roberts/project/pi_qc88/wf287/memory_r2")
sys.path.insert(0, str(ROOT / "src/src/verl"))
from verl.rema_trainer.memory.memory_core import topic_time as tt  # noqa: E402

S = Path("/nfs/roberts/scratch/pi_qc88/wf287/memory_r2")
CACHE = S / "workspace" / "embedding_cache"
RUNS = {"orig": "test16_joint_oss120b_20261109_224815",
        "topictime": "test8_insertonly_topictime_oss120b_20261202_072930",
        "tt_bgprev_guard": "test8_insertonly_topictime_bgprev_guard_oss120b_20261202_075626"}
TOPIC_TIME = {"topictime", "tt_bgprev_guard"}
SIM_MIN, K_SPK, K_TIME, K_NOTIME = 0.1, 30, 15, 30
STOP = set("the a an of to in on and or is was were for with at by from her his their she he they it that this be as "
           "i my me you your what when where who how did does do which".split())
TURNS = {}
for k, ts in json.load(open(ROOT / "src/data/locomo/svd_info_out/session_turns.json")).items():
    for t in ts:
        TURNS[(k.split("|")[0], t["dia_id"])] = t["text"]

MISS = Counter()


def emb(t):
    h = hashlib.sha256(f"{t}|openai|text-embedding-3-small".encode()).hexdigest()
    p = CACHE / h[:2] / f"{h}.npy"
    if not p.exists():
        MISS["miss"] += 1
        return None
    MISS["hit"] += 1
    return np.load(p)


class CachedMemory:
    """Just enough of Memory for topic_time.select_entries; missing embeddings -> zero vector (never retrieved)."""
    def __init__(self, entries):
        self.memories = entries

    def _get_embedding(self, t):
        v = emb(t)
        return np.zeros(1536, np.float32) if v is None else v

    def _get_embeddings_batch(self, ts):
        return [self._get_embedding(t) for t in ts]


def words(s):
    return {w for w in re.findall(r"[a-z0-9]+", str(s).lower()) if w not in STOP}


def cover(gold, text):
    g = words(gold)
    return 1.0 if not g else len(g & words(text)) / len(g)


def retrieve_orig(ms, q, speakers):
    qv = emb(q)
    out = []
    for spk in speakers:
        sc = []
        for m in ms:
            if m["speaker"] != spk:
                continue
            v = emb(m["content"])
            if v is not None and qv is not None:
                sc.append((float(v @ qv / np.linalg.norm(v) / np.linalg.norm(qv)), m))
        sc.sort(key=lambda x: -x[0])
        out += [m for s, m in sc[:K_SPK] if s >= SIM_MIN]
    return out, "speaker_topk"


def load(name, run):
    D = S / "qa_dumps" / run
    items = json.load(open(S / "results" / f"{run}.json"))["items"]
    dump = {}
    for f in glob.glob(str(D / "test/step_unknown/*.jsonl")):
        for l in open(f):
            r = json.loads(l)
            dump[(r["conv_id"], r["qa_idx"])] = r
    banks = {Path(f).stem: json.load(open(f)) for f in glob.glob(str(D / "memory_bank/final/*.json"))}
    return items, dump, banks


def classify(name, it, r, bank, mem):
    evid = set(r.get("evidence") or [])
    if name in TOPIC_TIME:
        hits, info = tt.select_entries(mem, r["speakers"], it["question"], k_time=K_TIME, k_notime=K_NOTIME, min_sim=SIM_MIN)
        got, mode = [e for e, _ in hits], info["mode"]
        render = tt.render_content
    else:
        got, mode = retrieve_orig(bank, it["question"], r["speakers"])
        render = lambda e: e["content"]  # noqa: E731
    stored = [m for m in bank if evid & set(m.get("dia_ids", []))]
    ev_got = [m for m in got if evid & set(m.get("dia_ids", []))]
    src = " ".join(TURNS.get((it["conv_id"], d), "") for d in evid)
    g_src = cover(it["gold_answer"], src)
    g_ret = cover(it["gold_answer"], " ".join(render(m) for m in ev_got))
    g_bank = max((cover(it["gold_answer"], render(m)) for m in stored), default=0.0)
    if not stored:
        cls = "A not stored"
    elif not ev_got:
        cls = "B not retrieved"
    elif g_src >= 0.99 and g_ret < 0.99:
        cls = "C detail lost"
    else:
        cls = "D answer side"
    return dict(cls=cls, mode=mode, n_ret=len(got), n_stored=len(stored), g_src=g_src, g_ret=g_ret, g_bank=g_bank,
                q=it["question"], gold=it["gold_answer"], pred=it["predicted_answer"], ok=it["llm_score"] == 1,
                ev_mem=[render(m) for m in (ev_got or stored)][:3])


def main():
    data = {n: load(n, r) for n, r in RUNS.items()}
    keyed = {}
    for n, (items, _, _) in data.items():
        c = Counter((it["conv_id"], it["question"], str(it["gold_answer"])) for it in items)
        keyed[n] = {(it["conv_id"], it["question"], str(it["gold_answer"])): it for it in items
                    if c[(it["conv_id"], it["question"], str(it["gold_answer"]))] == 1}
    common = set.intersection(*(set(v) for v in keyed.values()))
    cats = ["all", "single_hop", "temporal", "multi_hop", "open_domain"]
    print(f"== paired judge (n={len(common)} unique keys)")
    print(f"{'A vs B':30s} " + " | ".join(f"{c:>26s}" for c in cats))
    for a, b in [("orig", "topictime"), ("orig", "tt_bgprev_guard"), ("topictime", "tt_bgprev_guard")]:
        cells = []
        for c in cats:
            ks = [k for k in common if c == "all" or keyed[a][k]["category_name"] == c]
            fx = sum(keyed[a][k]["llm_score"] != 1 and keyed[b][k]["llm_score"] == 1 for k in ks)
            br = sum(keyed[a][k]["llm_score"] == 1 and keyed[b][k]["llm_score"] != 1 for k in ks)
            p = binomtest(fx, fx + br).pvalue if fx + br else 1.0
            cells.append(f"{(fx - br) / len(ks):+.3f} {fx:3d}/{br:3d} p={p:.3f}")
        print(f"{a + ' -> ' + b:30s} " + " | ".join(f"{x:>26s}" for x in cells))
    print("   cell = diff (B - A), fixed/broke, exact McNemar p")

    res = {}
    for n, (items, dump, banks) in data.items():
        mems = {c: CachedMemory(ms) for c, ms in banks.items()}
        allm = [m for ms in banks.values() for m in ms]
        res[n] = {}
        for k in common:
            it = keyed[n][k]
            if it["category_name"] != "single_hop":
                continue
            r = dump[(it["conv_id"], it["qa_idx"])]
            res[n][k] = classify(n, it, r, banks[it["conv_id"]], mems[it["conv_id"]])
        rs = list(res[n].values())
        wrong = [x for x in rs if not x["ok"]]
        print(f"\n== {n}: bank {len(allm)} entries, {np.mean([len(m['content'].split()) for m in allm]):.1f} words/entry | "
              f"single-hop n {len(rs)} wrong {len(wrong)} | evidence stored {np.mean([x['n_stored'] > 0 for x in rs]):.1%} | "
              f"retrieved/question {np.mean([x['n_ret'] for x in rs]):.1f} | modes {dict(Counter(x['mode'] for x in rs))}")
        allc = Counter(x["cls"] for x in rs)
        wc = Counter(x["cls"] for x in wrong)
        for c in sorted(allc):
            print(f"   {c:18s} all {allc[c]:4d}  wrong {wc[c]:3d}  (err rate {wc[c] / allc[c]:.1%})")
    print(f"\nembedding cache: {dict(MISS)}")

    for n in ("topictime", "tt_bgprev_guard"):
        broke = [k for k in res["orig"] if res["orig"][k]["ok"] and not res[n][k]["ok"]]
        fixed = [k for k in res["orig"] if not res["orig"][k]["ok"] and res[n][k]["ok"]]
        print(f"\n### single-hop orig -> {n}: broke {len(broke)}, fixed {len(fixed)}")
        print("   broke by class in", n, dict(Counter(res[n][k]["cls"] for k in broke)))
        print("   fixed by class in orig", dict(Counter(res["orig"][k]["cls"] for k in fixed)))
        print("   broke, time mode:", dict(Counter(res[n][k]["mode"] for k in broke)))
    if len(sys.argv) > 1:
        json.dump({n: {"|".join(k): v for k, v in r.items()} for n, r in res.items()}, open(sys.argv[1], "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
