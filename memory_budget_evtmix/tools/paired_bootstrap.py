#!/usr/bin/env python3
"""Paired bootstrap of J and F1 differences between two E2 runs over the same test QAs (95% CI).

  python paired_bootstrap.py <baseline_run> <run> [<run> ...] [--cat temporal]
"""
import argparse, json, random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(run):
    return {(i["conv_id"], i["qa_idx"], i["question"]): i for i in json.load(open(ROOT / "results" / f"{run}.json"))["items"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base"); ap.add_argument("runs", nargs="+")
    ap.add_argument("--cat"); ap.add_argument("--B", type=int, default=5000)
    a = ap.parse_args()
    base = load(a.base)
    for run in a.runs:
        other = load(run)
        keys = [k for k in base if k in other and (not a.cat or base[k]["category_name"] == a.cat)]
        out = []
        for m in ("llm_score", "f1"):
            d = [(other[k].get(m) or 0) - (base[k].get(m) or 0) for k in keys]
            rng = random.Random(0)
            bs = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(a.B))
            out.append(f"{'J' if m == 'llm_score' else 'F1'} {sum(d)/len(d):+.3f} [{bs[int(.025*a.B)]:+.3f}, {bs[int(.975*a.B)]:+.3f}]")
        print(f"{run} vs {a.base} ({a.cat or 'all'}, n={len(keys)}): " + "  ".join(out))


if __name__ == "__main__":
    main()
