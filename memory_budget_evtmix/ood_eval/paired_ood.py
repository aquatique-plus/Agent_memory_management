#!/usr/bin/env python3
"""Paired bootstrap (95% CI) of OOD metric differences between two eval_ood runs over the same items.
  python paired_ood.py BASE_TAG RUN_TAG [RUN_TAG ...]    (MSC: j and f1; MemBench: acc and j)
"""
import json, random, sys
from pathlib import Path
R = Path(__file__).resolve().parent / "runs"

def load(tag, bench):
    return {(i["sample_id"], i["question"]): i for i in json.load(open(R / tag / bench / "scored.json"))["items"]}

def boot(d, B=4000):
    rng = random.Random(0)
    bs = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(B))
    return sum(d) / len(d), bs[int(.025 * B)], bs[int(.975 * B)]

base = sys.argv[1]
for run in sys.argv[2:]:
    out = []
    for bench, metrics in (("msc", ("j", "f1")), ("membench", ("acc", "j"))):
        a, b = load(base, bench), load(run, bench)
        keys = [k for k in a if k in b]
        for m in metrics:
            mean, lo, hi = boot([float(b[k].get(m) or 0) - float(a[k].get(m) or 0) for k in keys])
            out.append(f"{bench} {m} {100*mean:+.1f} [{100*lo:+.1f}, {100*hi:+.1f}]")
    print(f"{run} vs {base}: " + "  ".join(out))
