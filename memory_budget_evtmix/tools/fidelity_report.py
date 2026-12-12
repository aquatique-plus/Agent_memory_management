#!/usr/bin/env python3
"""Frame-1 report: memory size vs. fidelity across E2 runs, and *what* kind of information is lost.

For each run (a memr2_runs/qa_dumps/<run> dir with memory_bank/final and a results/<run>.json):
  size        memory tokens / dialogue tokens (lowercase \\b\\w+\\b, the training rule)
  quality     F1 and LLM-judge J, overall and temporal
  coverage    share of gold-evidence turns linked to >= 1 final memory
  retention   for QAs whose gold answer is in the evidence text: share of answer tokens kept in the memories
              linked to the evidence, overall and per information type (date, image, reason, name, other)
  probe ret.  same retention for the label-free synthetic probes (if --probes is given), test convs only

  python fidelity_report.py --runs E2_N2step10_2026... E2_OA_... [--probes ../probes/locomo_probes_qwen7b.json]
  python fidelity_report.py --all            # every run in qa_dumps that has a results JSON
"""
import argparse
import glob
import json
import re
from collections import defaultdict
from pathlib import Path

from fact_coverage import CAT, LOCOMO, ROOT, toks as _toks


def toks(s):
    return set(_toks(s))

MONTHS = "january february march april may june july august september october november december".split()
REL = re.compile(r"\b(yesterday|today|tomorrow|tonight|last|next|ago|recently|weekend|this (week|month|year))\b", re.I)


def load_raw_turns():
    """(conv, dia_id) -> dict(speaker, text, caption, date); plus dialogue token count per conv."""
    turns, dtoks = {}, defaultdict(int)
    for conv in json.load(open(LOCOMO)):
        c = conv["conversation"]
        for k, v in c.items():
            if not (re.fullmatch(r"session_\d+", k) and isinstance(v, list)):
                continue
            for t in v:
                turns[(conv["sample_id"], t["dia_id"])] = dict(
                    speaker=t["speaker"], text=t.get("text", ""), caption=t.get("blip_caption", "") or "",
                    date=c.get(f"{k}_date_time", ""))
                dtoks[conv["sample_id"]] += len(re.findall(r"\b\w+\b", t.get("text", "").lower()))
    return turns, dtoks


def info_type(q, ev_turns):
    """Coarse type of the information a QA asks for (first match wins)."""
    gold, ques = str(q["gold_answer"]), q["question"].lower()
    if q["category"] == 2 or re.search(r"\b(19|20)\d\d\b", gold) or any(m in gold.lower() for m in MONTHS):
        return "date"
    gt = toks(gold)
    if any(gt and len(gt & toks(t["caption"])) / len(gt) >= 0.5 for t in ev_turns) or "photo" in ques or "picture" in ques:
        return "image"
    if ques.startswith("why") or re.search(r"\b(reason|inspired|motivat|because|purpose)\b", ques):
        return "reason"
    if re.fullmatch(r"([A-Z][\w'.-]*\s?)+", gold.strip()):
        return "name"
    return "other"


def mem_index(dump):
    idx, ntok, nent, rel, ab = defaultdict(lambda: defaultdict(list)), 0, 0, 0, 0
    for f in glob.glob(str(dump / "memory_bank/final/*.json")):
        cid = Path(f).stem
        for m in json.load(open(f)):
            c = m.get("content", "")
            nent += 1
            ntok += len(re.findall(r"\b\w+\b", c.lower()))
            rel += bool(REL.search(c))
            ab += bool(re.search(r"\b(19|20)\d\d\b", c) or any(mo in c.lower() for mo in MONTHS))
            for d in set(m.get("dia_ids", [])) | {h["dia_id"] for h in m.get("mention_history", [])}:
                idx[cid][d].append(c)
    return idx, ntok, nent, rel, ab


def retention(gold, contents):
    g = toks(gold)
    return len(g & toks(" ".join(contents))) / len(g) if g else None


def run_report(run, turns, dtoks, probes):
    dump = ROOT / "qa_dumps" / run
    res_f = ROOT / "results" / f"{run}.json"
    if not (dump / "memory_bank/final").is_dir() or not res_f.exists():
        return None
    idx, ntok, nent, rel, ab = mem_index(dump)
    convs = sorted(idx)
    judge = {(i["conv_id"], i["qa_idx"], i["question"]): i.get("llm_score") for i in json.load(open(res_f))["items"]}
    r = dict(run=run, entries=nent, mem_d=ntok / sum(dtoks[c] for c in convs), rel=rel / max(nent, 1), abs=ab / max(nent, 1))
    f1, J, f1t, Jt, ev_all, ev_cov = [], [], [], [], 0, 0
    ret_by = defaultdict(list)
    for f in glob.glob(str(dump / "test/step_unknown/*.jsonl")):
        for line in open(f):
            q = json.loads(line)
            c = q["conv_id"]
            j = judge.get((c, q["qa_idx"], q["question"])) or 0
            f1.append(q["f1"]); J.append(j)
            if q["category"] == 2:
                f1t.append(q["f1"]); Jt.append(j)
            ev = [d for d in q.get("evidence", []) if (c, d) in turns]
            ev_all += len(ev); ev_cov += sum(d in idx[c] for d in ev)
            if not ev:
                continue
            ev_turns = [turns[(c, d)] for d in ev]
            src = " ".join(t["text"] + " " + t["caption"] for t in ev_turns)
            in_src = retention(q["gold_answer"], [src])
            if in_src is None or in_src < 0.5:   # answer not literally in the turn: not a retention test
                continue
            kept = retention(q["gold_answer"], [m for d in ev for m in idx[c].get(d, [])])
            ret_by["ALL"].append(kept)
            ret_by[info_type(q, ev_turns)].append(kept)
    mean = lambda x: sum(x) / len(x) if x else float("nan")
    r.update(F1=mean(f1), J=mean(J), F1_t=mean(f1t), J_t=mean(Jt), cov=ev_cov / max(ev_all, 1),
             ret={k: (mean(v), len(v)) for k, v in ret_by.items()})
    if probes:
        pr = []
        for c in convs:
            for s, ps in probes.get(c, {}).items():
                for p in ps:
                    v = retention(p["answer"], idx[c].get(p["dia_id"], []))
                    if v is not None:
                        pr.append(v)
        r["probe_ret"] = (mean(pr), len(pr))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--probes")
    ap.add_argument("--out", help="also write the markdown table here")
    a = ap.parse_args()
    runs = a.runs or []
    if a.all:
        runs = sorted(p.name for p in (ROOT / "qa_dumps").iterdir() if (ROOT / "results" / f"{p.name}.json").exists())
    probes = json.load(open(a.probes)) if a.probes and Path(a.probes).exists() else None
    turns, dtoks = load_raw_turns()
    types = ["ALL", "date", "image", "reason", "name", "other"]
    hdr = ("| run | entries | mem/D | F1 | J | temporal J | ev. coverage | " + " | ".join(f"ret {t}" for t in types)
           + " | rel-time mem | abs-date mem |" + (" probe ret |" if probes else ""))
    lines = [hdr, "|" + "---|" * (hdr.count("|") - 1)]
    for run in runs:
        r = run_report(run, turns, dtoks, probes)
        if r is None:
            print(f"[skip] {run}: no bank/results")
            continue
        cells = [re.sub(r"_\d{8}_\d{6}$", "", run), f"{r['entries']}", f"{r['mem_d']:.3f}", f"{r['F1']:.3f}", f"{r['J']:.3f}",
                 f"{r['J_t']:.3f}", f"{r['cov']:.1%}"]
        cells += [f"{r['ret'].get(t, (float('nan'), 0))[0]:.1%} (n={r['ret'].get(t, (0, 0))[1]})" for t in types]
        cells += [f"{r['rel']:.1%}", f"{r['abs']:.1%}"]
        if probes:
            cells.append(f"{r['probe_ret'][0]:.1%} (n={r['probe_ret'][1]})")
        lines.append("| " + " | ".join(cells) + " |")
    md = "\n".join(lines)
    print(md)
    if a.out:
        Path(a.out).write_text(md + "\n")


if __name__ == "__main__":
    main()
