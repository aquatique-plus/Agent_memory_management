#!/usr/bin/env python3
"""Apply the deterministic post-processing to a saved E2 run's final banks, as a new run dir for budget_eval.

  python postprocess_banks.py RUN [--dates] [--captions] [--consolidate] [--suffix PP]
Writes memr2_runs/qa_dumps/<RUN>_<suffix>/ with memory_bank/final/*.json (modified) and a copy of test/step_unknown,
and memr2_runs/results/<RUN>_<suffix>.json is NOT created (budget_eval + scoring produce the scores).
Dates are resolved against the session date of each entry's first source turn (from locomo10.json).
"""
import argparse, glob, importlib.util, json, shutil, sys, uuid
from collections import Counter
from pathlib import Path

from fidelity_report import load_raw_turns

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT.parent / "Agent_memory_management-main/Agent_memory_management-8sess/src/src/verl/verl/rema_trainer/memory/memory_core"


def load(name):
    spec = importlib.util.spec_from_file_location(name, CORE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class BankMemory:
    """Minimal stand-in for Memory with the methods postprocess / consolidate use (no embeddings)."""

    def __init__(self, entries, sample_id):
        self.memories = [dict(e) for e in entries]
        self.dia_ids_set = {d for e in entries for d in e.get("dia_ids", [])}
        self.sample_id = sample_id

    def update(self, memory_id, content, dia_id, session_id=None, session_time=None):
        for m in self.memories:
            if m["memory_id"] == memory_id:
                m["content"] = content
                return m

    def delete(self, memory_id):
        for i, m in enumerate(self.memories):
            if m["memory_id"] == memory_id:
                self.memories.pop(i)
                return True
        return False

    def insert(self, sample_id, session_id, session_time, speaker, content, dia_id):
        e = {"memory_id": uuid.uuid4().hex[:8], "sample_id": sample_id, "session_id": session_id,
             "session_time": session_time, "first_session_id": session_id, "first_session_time": session_time,
             "last_session_id": session_id, "last_session_time": session_time, "speaker": speaker,
             "content": content, "dia_ids": [dia_id],
             "mention_history": [{"dia_id": dia_id, "session_id": session_id, "session_time": session_time}]}
        self.memories.append(e)
        self.dia_ids_set.add(dia_id)
        return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--dates", action="store_true")
    ap.add_argument("--captions", action="store_true")
    ap.add_argument("--consolidate", action="store_true")
    ap.add_argument("--suffix", default="PP")
    a = ap.parse_args()
    pp, cons = load("postprocess"), load("consolidate")
    turns, _ = load_raw_turns()
    src = ROOT / "qa_dumps" / a.run
    dst = ROOT / "qa_dumps" / f"{a.run}_{a.suffix}"
    if dst.exists():
        shutil.rmtree(dst)
    (dst / "memory_bank/final").mkdir(parents=True)
    shutil.copytree(src / "test", dst / "test")
    stats = Counter()
    for f in sorted(glob.glob(str(src / "memory_bank/final/*.json"))):
        conv = Path(f).stem
        bank = json.load(open(f))
        stats["entries_in"] += len(bank)
        mem = BankMemory(bank, conv)
        if a.dates:
            for m in mem.memories:
                d = (m.get("dia_ids") or [None])[0]
                st = turns[(conv, d)]["date"] if (conv, d) in turns else pp.entry_session_time(m)
                new = pp.normalize_dates(m["content"], st)
                if new != m["content"]:
                    m["content"] = new
                    stats["dates_rewritten"] += 1
        if a.captions:
            cap_turns = []
            for (c, d), t in turns.items():
                if c == conv and t["caption"]:
                    sess = int(d[1:].split(":")[0])
                    cap_turns.append({"speaker": t["speaker"], "dia_id": d, "session_id": sess,
                                      "session_time": t["date"], "blip_caption": t["caption"]})
            stats["captions_injected"] += pp.inject_captions(mem, cap_turns, sample_id=conv)
        if a.consolidate:
            nd, nm = cons.consolidate(mem, session_id=0)
            stats["chatter_deleted"] += nd
            stats["duplicates_merged"] += nm
        stats["entries_out"] += len(mem.memories)
        json.dump(mem.memories, open(dst / "memory_bank/final" / f"{conv}.json", "w"), indent=1, ensure_ascii=False)
    print(f"[postprocess] {a.run} -> {dst.name}: {dict(stats)}")


if __name__ == "__main__":
    main()
