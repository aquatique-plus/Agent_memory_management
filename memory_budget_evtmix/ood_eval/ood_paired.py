"""Paired bootstrap of OOD runs vs a base run: python ood_paired.py BASE RUN... (dirs under eval_ood/runs)."""
import json, random, sys
from pathlib import Path
R = Path(__file__).resolve().parent / "runs"
def load(run, b):
    return {i["sample_id"]: i for i in json.load(open(R / run / b / "scored.json"))["items"]}
def boot(d, B=5000):
    random.seed(0); n = len(d)
    m = sorted(sum(random.choice(d) for _ in range(n)) / n for _ in range(B))
    return sum(d) / n, m[int(.025 * B)], m[int(.975 * B)]
base, runs = sys.argv[1], sys.argv[2:]
for b, keys in (("msc", ("f1", "j")), ("membench", ("acc", "j"))):
    bs = load(base, b)
    for r in runs:
        rs = load(r, b); ids = sorted(set(bs) & set(rs))
        out = [f"{k} {rs and sum(float(rs[i][k]) for i in ids)/len(ids):.3f} diff %+.3f [%+.3f, %+.3f]" % boot([float(rs[i][k]) - float(bs[i][k]) for i in ids]) for k in keys]
        print(f"{b:9s} {r:22s} n={len(ids)}  " + "  |  ".join(out))
