#!/usr/bin/env python3
"""Evidence-coverage diagnostic for the fact-extraction / memory pipeline.

For each test QA: are its gold evidence turns (dia_ids) linked to any memory in the
final memory bank, or to any memory ever inserted (memory_ops log)? And does the gold
answer survive in the text of those memories? Results are broken down by category and
by LLM-judge correctness.

Usage:
  python fact_coverage.py --run E2_N2step10_20261116_195106 [--samples 40]
"""
import argparse
import glob
import json
import re
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCOMO = ROOT.parent / "Agent_memory_management-main/Agent_memory_management-8sess/src/data/locomo/locomo10.json"
CAT = {1: "multi_hop", 2: "temporal", 3: "open_domain", 4: "single_hop"}
STOP = set("a an the of to in on at for and or is was were be with by from as it its that this "
           "he she they her his their them i you we my our".split())


def toks(s):
    return [w for w in re.findall(r"[a-z0-9]+", str(s).lower()) if w not in STOP]


def load_turns():
    turns = {}
    for conv in json.load(open(LOCOMO)):
        c = conv["conversation"]
        for k, v in c.items():
            if not (k.startswith("session_") and isinstance(v, list)):
                continue
            t = c.get(f"{k}_date_time", "")
            for turn in v:
                txt = turn.get("text", "")
                if turn.get("blip_caption"):
                    txt += f" [image: {turn['blip_caption']}]"
                turns[(conv["sample_id"], turn["dia_id"])] = (turn["speaker"], txt, t)
    return turns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--samples", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dump = ROOT / "qa_dumps" / a.run
    turns = load_turns()

    # final memory bank: dia_id -> list of memory contents
    final = defaultdict(lambda: defaultdict(list))
    n_mem = {}
    for f in glob.glob(str(dump / "memory_bank/final/*.json")):
        cid = Path(f).stem
        mems = json.load(open(f))
        n_mem[cid] = len(mems)
        for m in mems:
            ids = set(m.get("dia_ids", [])) | {h["dia_id"] for h in m.get("mention_history", [])}
            for d in ids:
                final[cid][d].append(m["content"])

    # every insert/update ever applied (rollout 0)
    ever = defaultdict(lambda: defaultdict(list))
    ops_count = defaultdict(lambda: defaultdict(int))
    for f in glob.glob(str(dump / "memory_ops/*.jsonl")):
        for line in open(f):
            o = json.loads(line)
            if o.get("rollout_idx", 0) != 0:
                continue
            ops_count[o["conv_id"]][(o["op"], o["status"])] += 1
            if o["status"] == "success" and o["op"] in ("insert", "update") and o.get("dia_id"):
                ever[o["conv_id"]][o["dia_id"]].append(o["content"])

    judge = {}
    res = json.load(open(ROOT / "results" / f"{a.run}.json"))
    for it in res["items"]:
        judge[(it["conv_id"], it["qa_idx"], it["question"])] = it.get("llm_score")

    qas = []
    for f in glob.glob(str(dump / "test/step_unknown/*.jsonl")):
        for line in open(f):
            q = json.loads(line)
            q["llm"] = judge.get((q["conv_id"], q["qa_idx"], q["question"]))
            qas.append(q)

    # ---- turn-level coverage
    print(f"=== run {a.run}")
    all_turns = [k for k in turns if k[0] in n_mem]
    cov_t = sum(1 for (c, d) in all_turns if d in final[c])
    print(f"memories: {sum(n_mem.values())}  turns: {len(all_turns)}  "
          f"turns linked to >=1 final memory: {cov_t/len(all_turns):.1%}")
    ev_turns = {(q["conv_id"], d) for q in qas for d in q.get("evidence", []) if (q["conv_id"], d) in turns}
    ev_cov = sum(1 for (c, d) in ev_turns if d in final[c])
    ev_ever = sum(1 for (c, d) in ev_turns if d in ever[c])
    print(f"gold-evidence turns: {len(ev_turns)}  linked in final: {ev_cov/len(ev_turns):.1%}  "
          f"ever inserted/updated: {ev_ever/len(ev_turns):.1%}")
    tot = defaultdict(int)
    for c in ops_count:
        for k, v in ops_count[c].items():
            tot[k] += v
    print("ops:", dict(tot))

    # ---- QA-level
    buckets = defaultdict(lambda: defaultdict(list))
    for q in qas:
        c = q["conv_id"]
        ev = [d for d in q.get("evidence", []) if (c, d) in turns]
        if not ev:
            continue
        covered = [d for d in ev if d in final[c]]
        frac = len(covered) / len(ev)
        mem_txt = " ".join(m for d in covered for m in final[c][d])
        gold = set(toks(q["gold_answer"]))
        ans_in_mem = len(gold & set(toks(mem_txt))) / len(gold) if gold else 0
        ans_in_turn = len(gold & set(toks(" ".join(turns[(c, d)][1] for d in ev)))) / len(gold) if gold else 0
        status = "full" if frac == 1 else ("partial" if frac > 0 else "none")
        q.update(_frac=frac, _status=status, _ans_mem=ans_in_mem, _ans_turn=ans_in_turn, _ev=ev, _covered=covered)
        for key in ("ALL", CAT.get(q["category"], q["category"])):
            buckets[key]["frac"].append(frac)
            buckets[key][status].append(q["llm"] or 0)
            if ans_in_turn >= 0.5:  # answer is literally in the evidence turn
                buckets[key]["ans_lost"].append(ans_in_mem < 0.5)

    print("\ncategory      n   ev_cov  acc|full  acc|part  acc|none  n_none  ans_in_turn_but_lost_in_mem")
    for k, b in buckets.items():
        n = len(b["frac"])
        mean = lambda xs: (sum(xs) / len(xs)) if xs else float("nan")
        print(f"{k:12s} {n:4d}  {mean(b['frac']):6.1%}  {mean(b['full']):8.1%}  {mean(b['partial']):8.1%}  "
              f"{mean(b['none']):8.1%}  {len(b['none']):6d}  {mean(b['ans_lost']):.1%} (n={len(b['ans_lost'])})")

    random.seed(a.seed)
    wrong_none = [q for q in qas if q.get("_status") == "none" and not q["llm"]]
    wrong_lost = [q for q in qas if q.get("_status") == "full" and not q["llm"] and q["_ans_turn"] >= 0.5 and q["_ans_mem"] < 0.5]
    print(f"\n#wrong & evidence never stored: {len(wrong_none)}   #wrong & stored but answer detail dropped: {len(wrong_lost)}")
    for title, pool in (("MISSED EVIDENCE (wrong QA)", wrong_none), ("DETAIL LOST (wrong QA)", wrong_lost)):
        print(f"\n################ {title}")
        for q in random.sample(pool, min(a.samples, len(pool))):
            c = q["conv_id"]
            print(f"\n[{c} cat={CAT.get(q['category'])}] Q: {q['question']}  | gold: {q['gold_answer']}  | pred: {q['predicted_answer']}")
            for d in q["_ev"]:
                spk, txt, t = turns[(c, d)]
                print(f"   {d} ({t}) {spk}: {txt[:300]}")
                for m in final[c].get(d, []):
                    print(f"      -> MEM: {m}")
                if d not in final[c] and d in ever[c]:
                    print(f"      -> (was stored, later overwritten): {ever[c][d][-1]}")


if __name__ == "__main__":
    main()
