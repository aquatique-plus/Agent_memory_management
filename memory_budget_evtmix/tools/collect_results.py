#!/usr/bin/env python
"""Summarize 8-session memory-training runs: per-step training curves, validation F1 (best step and
step 10), and LoCoMo test (F1, BLEU-1, per-category F1, final memory / dialogue, entries).

Usage: python collect_results.py <out_dir> NAME=TRAIN_LOG[,TEST_LOG[,TEST_LOG...]] ...
  TRAIN_LOG  slurm .out or W&B output.log of the training run (lines with 'step:N - k:v - ...')
  TEST_LOG   log of a 32-session test run (lines '[LocomoScore] conv_id=...' and 'test/acc/locomo:...');
             the checkpoint step is read from the log ("global_step_N"), or give it as TEST_LOG@N.
Writes <out_dir>/<NAME>_steps.csv and <out_dir>/summary.json (merged with any existing one).
Memory/dialogue uses the training tokenizer rule (lowercase \\b\\w+\\b) on all sessions of the test convs.
"""
import csv, json, os, re, sys

LOCOMO = os.path.join(os.environ["CODE_ROOT"], "src/data/locomo/locomo10.json")
TEST_IDS = ["conv-41", "conv-49", "conv-50", "conv-42", "conv-48", "conv-30", "conv-26"]
KEYS = {"train_f1": "train/acc", "val_f1": "val/acc/locomo", "mem_tokens": "memory/memory_token_count",
        "mem_entries": "memory/memory_size", "insert": "memory/memory_insert_count",
        "update": "memory/memory_update_count", "delete": "memory/memory_delete_count",
        "comp_ratio": "memory/memory_compression_ratio", "sec_per_step": "timing_s/step"}

def tok(s): return len(re.findall(r"\b\w+\b", (s or "").lower()))

def dialogue_tokens():
    data = json.load(open(LOCOMO))
    d = {}
    for c in data:
        d[c["sample_id"]] = sum(tok(t.get("text", "")) for k, v in c["conversation"].items()
                                if re.fullmatch(r"session_\d+", k) for t in v)
    return sum(d[t] for t in TEST_IDS)

def parse_steps(path):
    rows = {}
    for line in open(path, errors="ignore"):
        m = re.search(r"step:(\d+) - (.*)", line)
        if not m: continue
        kv = dict(re.findall(r"([\w/\-\.]+):(-?[0-9.eE+\-]+)", m.group(2)))
        if not any(v in kv for v in KEYS.values()): continue
        r = rows.setdefault(int(m.group(1)), {"step": int(m.group(1))})
        for k, src in KEYS.items():
            if src in kv: r[k] = float(kv[src])
    return [rows[s] for s in sorted(rows)]

def parse_test(path, Dt):
    s = open(path, errors="ignore").read()
    last = {}
    for m in re.finditer(r"conv_id=(conv-\d+) chunk_id=(\d+) mem_size=(\d+) mem_tokens=(\d+)", s):
        cid, ch, sz, mt = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))
        if cid not in last or ch >= last[cid][0]: last[cid] = (ch, sz, mt)
    f = lambda k: (re.findall(rf"test/{k}:([0-9.]+)", s) or [None])[-1]
    mem = sum(v[2] for v in last.values()); ent = sum(v[1] for v in last.values())
    out = {"f1": f("acc/locomo"), "bleu1": f("bleu/locomo"), "convs": len(last), "mem_tokens": mem,
           "entries": ent, "mem_over_dialogue": round(mem / Dt, 4) if last else None}
    for c in ["single_hop", "multi_hop", "temporal", "open_domain"]: out[c + "_f1"] = f(c + "_f1")
    out = {k: (float(v) if isinstance(v, str) else v) for k, v in out.items()}
    steps = re.findall(r"global_step_(\d+)/hf_fixed", s)
    out["ckpt_step"] = int(steps[-1]) if steps else None
    return out

def main():
    out_dir = sys.argv[1]; os.makedirs(out_dir, exist_ok=True)
    sp = os.path.join(out_dir, "summary.json")
    summary = json.load(open(sp)) if os.path.exists(sp) else {}
    Dt = dialogue_tokens()
    for arg in sys.argv[2:]:
        name, paths = arg.split("=", 1)
        paths = paths.split(",")
        rows = parse_steps(paths[0])
        with open(os.path.join(out_dir, f"{name}_steps.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["step"] + list(KEYS)); w.writeheader(); w.writerows(rows)
        val = {r["step"]: r["val_f1"] for r in rows if "val_f1" in r}
        trained = [s for s in val if s > 0]
        best = max(trained, key=lambda s: val[s]) if trained else None
        last = max(trained) if trained else None
        entry = {"train_log": paths[0], "val_f1": val, "best_val_step": best,
                 "best_val_f1": val.get(best), "last_step": last, "last_val_f1": val.get(last), "tests": {}}
        for tp in paths[1:]:
            tp, _, st = tp.partition("@")
            t = parse_test(tp, Dt)
            if st: t["ckpt_step"] = int(st)
            t["log"] = tp
            entry["tests"][str(t["ckpt_step"])] = t
        summary[name] = entry
        print(name, json.dumps({k: entry[k] for k in ("best_val_step", "best_val_f1", "last_step", "last_val_f1")}),
              {k: {kk: t[kk] for kk in ("f1", "mem_over_dialogue", "entries")} for k, t in entry["tests"].items()})
    summary["_test_dialogue_tokens"] = Dt
    json.dump(summary, open(sp, "w"), indent=1)

if __name__ == "__main__":
    main()
