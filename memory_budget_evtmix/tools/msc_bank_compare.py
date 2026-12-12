#!/usr/bin/env python
"""Compare MSC memory banks of two OOD runs (default: C = 8s insert-only step 10, insert-only at test;
E = N2 step 10, α 0.30 λ 1.0 joint, all ops) item by item, to explain the MSC J gap.

Usage: python -I msc_bank_compare.py [RUN_A RUN_B]   (run dirs under eval_ood/runs; default C_full_v2 E_N2step10_full)
Prints a report; also writes msc_bank_compare_<A>_vs_<B>.txt and a per-item CSV next to this script.

"Answer in bank": max over entries of (gold content tokens found in the entry / gold content tokens) >= 0.5.
Tokens = lowercase \\b\\w+\\b (same unit as the other tables); stopwords removed for the answer match only.
"""
import csv, glob, json, os, re, sys
from collections import Counter, defaultdict

RUNS = os.path.join(os.environ["MEMR2_ROOT"], "eval_ood/runs")
DATA = os.path.join(os.environ["CODE_ROOT"], "src/testing/pipeline_test_msc/dataset/"
                    "msc_self_instruct_step_4_with_gpt_clean_qa_v2.json")
HERE = os.path.dirname(os.path.abspath(__file__))
STOP = set("a an the of to in on for and or is are was were be been he she they his her their it its i you my "
           "your we our that this with at by as from about speaker did do does what which who mentioned".split())

tok = lambda s: re.findall(r"\b\w+\b", (s or "").lower())
content = lambda s: [t for t in tok(s) if t not in STOP and not re.fullmatch(r"speaker_\d+_[ab]|\d+_[ab]", t)]

def recall(gold, text):
    g = set(content(gold))
    return len(g & set(tok(text))) / len(g) if g else 0.0

def best_entry(gold, entries):
    best = max(entries, key=lambda e: recall(gold, e["content"]), default=None)
    return (recall(gold, best["content"]), best["content"]) if best else (0.0, "")

def load(run):
    items = {x["sample_id"]: x for x in json.load(open(f"{RUNS}/{run}/msc/scored.json"))["items"]}
    banks = {}
    for f in glob.glob(f"{RUNS}/{run}/msc/memory_store/msc_item_*.json"):
        if f.endswith("_metadata.json"): continue
        banks[os.path.basename(f)[:-5]] = json.load(open(f))
    return items, banks

def main():
    A, B = (sys.argv[1:3] if len(sys.argv) >= 3 else ["C_full_v2", "E_N2step10_full"])
    data = {f"msc_item_{i}": d for i, d in enumerate(json.load(open(DATA)))}
    ia, ba = load(A); ib, bb = load(B)
    ids = sorted(set(ia) & set(ib), key=lambda s: int(s.split("_")[-1]))
    out, rows = [], []
    p = out.append

    # ---- per-item measures
    for sid in ids:
        d, xa, xb = data[sid], ia[sid], ib[sid]
        gold = xa["answer"]
        sess = [" ".join(t["text"] for t in s["dialog"]) for s in d["previous_dialogs"]]
        ev = max(range(len(sess)), key=lambda k: recall(gold, sess[k])) if sess else -1
        r = dict(sid=sid, q=xa["question"], gold=gold, ev_sess=ev + 1, ev_in_dialog=max(recall(gold, s) for s in sess) >= 0.5)
        for tag, x, bank in [("A", xa, ba.get(sid, [])), ("B", xb, bb.get(sid, []))]:
            rb, eb = best_entry(gold, bank)
            ru = max((recall(gold, m) for m in x["memories_used"]), default=0.0)
            r.update({f"{tag}_j": x["j"], f"{tag}_f1": x["f1"], f"{tag}_resp": x["response"],
                      f"{tag}_n": len(bank), f"{tag}_tok": sum(len(tok(e["content"])) for e in bank),
                      f"{tag}_inbank": rb >= 0.5, f"{tag}_inret": ru >= 0.5, f"{tag}_best": eb,
                      f"{tag}_sess": Counter(e.get("session_id") for e in bank),
                      f"{tag}_multi": sum(1 for e in bank if len(e.get("mention_history", [])) > 1
                                          or e.get("first_session_id") != e.get("last_session_id"))})
        rows.append(r)
    n = len(rows)
    S = lambda f: sum(f(r) for r in rows)

    p(f"# MSC memory-bank comparison: A = {A}  vs  B = {B}  ({n} items, 1 question each)\n")
    p("## Size")
    for t in "AB":
        ne, nt = S(lambda r: r[f"{t}_n"]) / n, S(lambda r: r[f"{t}_tok"]) / n
        p(f"  {t}: {ne:.1f} entries/item, {nt:.0f} tokens/item, {nt / ne:.1f} tokens/entry, "
          f"entries touched again (multi-mention / updated): {S(lambda r: r[f'{t}_multi']) / max(S(lambda r: r[f'{t}_n']), 1):.1%}")
    p(f"  retrieval top_k = 30 of ~{S(lambda r: r['A_n']) / n:.0f} / ~{S(lambda r: r['B_n']) / n:.0f} entries, so retrieval returns most of the bank.\n")

    p("## Judge (J), paired")
    both = S(lambda r: r["A_j"] and r["B_j"]); ao = S(lambda r: r["A_j"] and not r["B_j"])
    bo = S(lambda r: r["B_j"] and not r["A_j"]); nn = n - both - ao - bo
    p(f"  J: A {S(lambda r: r['A_j']) / n:.3f}  B {S(lambda r: r['B_j']) / n:.3f}")
    p(f"  both right {both} | A only {ao} | B only {bo} | both wrong {nn}   (net A − B = {ao - bo} items)\n")

    p("## Is the gold answer still in memory? (best single entry covers ≥ 50% of gold content tokens)")
    p(f"  answer findable in the dialogue at all: {S(lambda r: r['ev_in_dialog'])}/{n}")
    for t in "AB":
        p(f"  {t}: in bank {S(lambda r: r[f'{t}_inbank'])}/{n}, in retrieved top-30 {S(lambda r: r[f'{t}_inret'])}/{n}")
    p("  2x2 (A in bank, B in bank):")
    for a in (True, False):
        for b in (True, False):
            sub = [r for r in rows if r["A_inbank"] == a and r["B_inbank"] == b]
            if sub:
                p(f"    A {'in ' if a else 'out'} / B {'in ' if b else 'out'}: {len(sub):3d} items, "
                  f"J A {sum(r['A_j'] for r in sub) / len(sub):.2f}  B {sum(r['B_j'] for r in sub) / len(sub):.2f}")
    lost = [r for r in rows if r["A_j"] and not r["B_j"]]
    p(f"\n## The {len(lost)} items A gets right and B gets wrong")
    c = Counter("B lost the fact (not in B bank)" if not r["B_inbank"] else
                ("in B bank but not retrieved" if not r["B_inret"] else "in B bank + retrieved, answer still wrong")
                for r in lost)
    for k, v in c.most_common(): p(f"  {k}: {v}")
    gained = [r for r in rows if r["B_j"] and not r["A_j"]]
    c = Counter("A lost the fact" if not r["A_inbank"] else "in A bank, A answered wrong" for r in gained)
    p(f"  (reverse, {len(gained)} items B right / A wrong: " + ", ".join(f"{k} {v}" for k, v in c.items()) + ")\n")

    p("## By evidence session (session whose text best matches the gold answer)")
    p("  sess | items | J A | J B | in-bank A | in-bank B | entries/item from that session A / B")
    for s in sorted(set(r["ev_sess"] for r in rows)):
        sub = [r for r in rows if r["ev_sess"] == s]
        m = len(sub)
        p(f"  {s:4d} | {m:5d} | {sum(r['A_j'] for r in sub) / m:.2f} | {sum(r['B_j'] for r in sub) / m:.2f} | "
          f"{sum(r['A_inbank'] for r in sub) / m:.2f}      | {sum(r['B_inbank'] for r in sub) / m:.2f}      | "
          f"{sum(r['A_sess'].get(s, 0) for r in rows) / n:.1f} / {sum(r['B_sess'].get(s, 0) for r in rows) / n:.1f}")
    p("")

    p("## Entry length distribution (tokens/entry)")
    for t, banks in (("A", ba), ("B", bb)):
        L = sorted(len(tok(e["content"])) for sid in ids for e in banks.get(sid, []))
        q = lambda f: L[int(f * (len(L) - 1))]
        p(f"  {t}: p10 {q(.1)}  p50 {q(.5)}  p90 {q(.9)}  mean {sum(L) / len(L):.1f}")
    p("")

    p("## Examples: A right, B wrong, fact missing from B's bank (first 12)")
    for r in [r for r in lost if not r["B_inbank"]][:12]:
        p(f"- [{r['sid']}, ev sess {r['ev_sess']}] Q: {r['q']}  | gold: {r['gold']}")
        p(f"    A said: {r['A_resp'][:90]!r}   best A entry: {r['A_best'][:140]!r}")
        p(f"    B said: {r['B_resp'][:90]!r}   best B entry: {r['B_best'][:140]!r}")
    p("\n## Examples: in B's bank and retrieved, B still wrong (first 6)")
    for r in [r for r in lost if r["B_inbank"] and r["B_inret"]][:6]:
        p(f"- [{r['sid']}] Q: {r['q']}  | gold: {r['gold']}  | B said: {r['B_resp'][:90]!r}  | B entry: {r['B_best'][:140]!r}")

    txt = "\n".join(out)
    print(txt)
    base = os.path.join(HERE, f"msc_bank_compare_{A}_vs_{B}")
    open(base + ".txt", "w").write(txt + "\n")
    keys = ["sid", "ev_sess", "gold", "A_j", "B_j", "A_inbank", "B_inbank", "A_inret", "B_inret", "A_n", "B_n",
            "A_tok", "B_tok", "A_resp", "B_resp", "A_best", "B_best", "q"]
    with open(base + ".csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(rows)

if __name__ == "__main__":
    main()
