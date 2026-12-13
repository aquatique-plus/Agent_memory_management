#!/usr/bin/env python3
"""Is there anything to choose? (step 0 of NEXT_EXPERIMENT.md, for runs of run_next.sh)

  python3 check_reroll.py next_check_random

1. Does a reroll help? Gain of a rerolled session at the next iteration (its own questions'
   F1 change minus the change of the sessions that were not rerolled), with a 95% interval.
   Placebo: the same difference one iteration BEFORE the reroll (should be ~0).
2. Do sessions differ? Spread of the per-session mean gains, against the same spread when
   the rerolled sessions are shuffled (pure noise). Real differences ~ sqrt(real^2 - noise^2).
Reads selector_metrics.jsonl only (global_session_scores, allocation).
"""
import collections, json, math, random, statistics as st, sys

T = "/nfs/roberts/scratch/cpsc4880/cpsc4880_hw627/memory2/test-outputs"


def load(run):
    M = [json.loads(l) for l in open(f"{T}/{run}/selector_metrics.jsonl")]
    score = {m["iteration"]: {(c, s): x for c, s, x in m["global_session_scores"]} for m in M}
    sel = {m["iteration"]: {(g["conversation_id"], g["session_id"]) for g in m["allocation"]} for m in M}
    return score, sel


def diffs(score, sel, lag):
    out = []
    for t in sorted(sel):
        a, b = (t, t + 1) if lag == 1 else (t - 1, t)
        if a not in score or b not in score:
            continue
        for c in sorted({k[0] for k in sel[t]}):
            d = {k: score[b][k] - score[a][k] for k in score[a] if k in score[b] and k[0] == c}
            on = [v for k, v in d.items() if k in sel[t]]
            off = [v for k, v in d.items() if k not in sel[t]]
            if on and off:
                out.append((t, st.mean(on) - st.mean(off)))
    return out


def ci(xs, n=4000):
    if len(xs) < 2:
        return float("nan"), float("nan")
    r = random.Random(0)
    bs = sorted(st.mean(r.choice(xs) for _ in xs) for _ in range(n))
    return bs[int(.025 * n)], bs[int(.975 * n) - 1]


def spread(score, sel, rng=None):
    on, off = collections.defaultdict(list), collections.defaultdict(list)
    for t in sorted(sel):
        if t not in score or t + 1 not in score:
            continue
        chosen = sel[t]
        if rng is not None:
            chosen = set()
            for c in {k[0] for k in sel[t]}:
                keys = sorted(k for k in score[t] if k[0] == c)
                chosen |= set(rng.sample(keys, sum(1 for k in sel[t] if k[0] == c)))
        for k in score[t]:
            if k in score[t + 1]:
                (on if k in chosen else off)[k].append(score[t + 1][k] - score[t][k])
    e = [st.mean(on[k]) - st.mean(off[k]) for k in on if len(on[k]) >= 2 and len(off[k]) >= 2]
    return (st.pstdev(e), len(e)) if len(e) > 2 else (float("nan"), len(e))


def main(run):
    score, sel = load(run)
    print(f"{run}: {len(score)} iterations")
    real = diffs(score, sel, 1)
    plac = diffs(score, sel, 0)
    for name, rows in (("reroll gain", real), ("placebo (should be ~0)", plac)):
        xs = [d for _, d in rows]
        lo, hi = ci(xs)
        print(f"  {name}: {st.mean(xs) if xs else float('nan'):+.4f}  95% [{lo:+.4f}, {hi:+.4f}]  ({len(xs)} conversation-iterations)")
    by = collections.defaultdict(list)
    for t, d in real:
        by[(t - 1) // 4].append(d)
    for b in sorted(by):
        lo, hi = ci(by[b])
        print(f"    iterations {4*b+1}-{4*b+4}: {st.mean(by[b]):+.4f}  95% [{lo:+.4f}, {hi:+.4f}]")
    r, n = spread(score, sel)
    fake = sorted(spread(score, sel, random.Random(s))[0] for s in range(300))
    fake = [f for f in fake if not math.isnan(f)]
    if fake and not math.isnan(r):
        hi = fake[int(.95 * len(fake))]
        print(f"  per-session spread {r:.4f} ({n} sessions); shuffled (noise) median {st.median(fake):.4f}, 95% {hi:.4f}")
        print(f"  -> {'sessions differ: something to choose' if r > hi else 'cannot tell sessions apart from noise'};"
              f" real differences about {math.sqrt(max(0.0, r*r - st.median(fake)**2)):.4f}")
    else:
        print("  per-session spread: too few repeated rerolls yet")


if __name__ == "__main__":
    main(sys.argv[1])
