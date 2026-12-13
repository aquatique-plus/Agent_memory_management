"""Per-iteration progress table for selector Stage 2 training.

Usage (from the repo root, any python3):
    python3 selector_pipeline/show_progress.py                       # newest train log, v1 metrics
    python3 selector_pipeline/show_progress.py --metrics <selector_metrics.jsonl> --log <train_*.log>
"""
import argparse
import glob
import json
import os
import re

V1_METRICS = "/nfs/roberts/scratch/cpsc4880/cpsc4880_hw627/memory2/test-outputs/selector_stage2_cotrain/selector_metrics.jsonl"
STEP_KEYS = {
    "qa_mix": "reasoning_reward/mean_qa_mix",
    "upd": "reasoning_reward/mean_update_ratio",
    "bonus": "reasoning_reward/bonus_rate",
    "pg_loss": "actor/pg_loss",
    "grad": "actor/grad_norm",
}


def step_metrics(log_path):
    out = {}
    if not log_path or not os.path.exists(log_path):
        return out
    ansi = re.compile(r"\x1b\[[0-9;]*m")
    for line in open(log_path, errors="ignore"):
        line = ansi.sub("", line)
        m = re.search(r"step:(\d+) - (.*)", line)
        if not m:
            continue
        vals = dict(re.findall(r"([\w/]+):(-?[\d.]+(?:e-?\d+)?)", m.group(2)))
        out[int(m.group(1))] = {k: float(vals[v]) for k, v in STEP_KEYS.items() if v in vals}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default=V1_METRICS)
    ap.add_argument("--log", default=None, help="train log (default: newest logs/train_*.log)")
    ap.add_argument("--window", type=int, default=5)
    args = ap.parse_args()
    log = args.log or max(glob.glob("logs/train_*.log"), key=os.path.getmtime, default=None)

    rows = [json.loads(l) for l in open(args.metrics)] if os.path.exists(args.metrics) else []
    steps = step_metrics(log)
    print(f"metrics: {args.metrics}\nlog:     {log}\n")
    hdr = f"{'iter':>4} {'globalQA':>8} {'localImp':>8} {'qa_mix':>7} {'update%':>7} {'bonus%':>6} {'pg_loss':>8} {'grad':>6}  selected (conv:session -> selector_reward)"
    print(hdr); print("-" * len(hdr))
    gq = []
    for r in rows:
        it = r["iteration"]; s = steps.get(it, {})
        gq.append(r["mean_global_qa_reward"])
        sel = ", ".join(f"{o['conversation_id'][-2:]}:s{o['session_id']}->{o['selector_reward']:+.2f}" for o in r["local_outcomes"])
        f = lambda k, fmt: format(s[k], fmt) if k in s else "-"
        print(f"{it:>4} {r['mean_global_qa_reward']:>8.3f} {r['mean_local_qa_improvement']:>8.3f} "
              f"{f('qa_mix', '7.3f'):>7} {(format(100*s['upd'], '6.1f') if 'upd' in s else '-'):>7} "
              f"{(format(100*s['bonus'], '5.1f') if 'bonus' in s else '-'):>6} {f('pg_loss', '8.3f'):>8} {f('grad', '6.3f'):>6}  {sel}")
    w = args.window
    if len(gq) >= 2 * w:
        prev, last = sum(gq[-2 * w:-w]) / w, sum(gq[-w:]) / w
        print(f"\nglobal QA: mean of last {w} = {last:.3f}, previous {w} = {prev:.3f}, change = {last - prev:+.3f}")
    elif gq:
        print(f"\nglobal QA mean so far = {sum(gq)/len(gq):.3f} (need {2*w} iterations for a {w}-vs-{w} trend)")
    print("memory-manager checkpoints are saved every 10 iterations; stop right after 10/20/30 to keep them.")


if __name__ == "__main__":
    main()
