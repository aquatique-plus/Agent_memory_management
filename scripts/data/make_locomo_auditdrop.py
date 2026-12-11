"""Write a LoCoMo json with the locomo-audit score-corrupting questions (errors.json, every error_type except
WRONG_CITATION) removed from the NON-test conversations only (train/val of DATA_SEED 2843377488: conv-43, conv-47,
conv-44); test conversations are untouched so test results stay comparable.
Usage: python scripts/data/make_locomo_auditdrop.py [--out src/data/locomo/locomo10_auditdrop_trainval.json]"""
import argparse, json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
AUD = Path("/nfs/roberts/scratch/pi_qc88/wf287/memory_r2/ext/locomo-audit_src/repo")
TEST = {"conv-26", "conv-30", "conv-41", "conv-42", "conv-48", "conv-49", "conv-50"}
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(REPO / "src/data/locomo/locomo10_auditdrop_trainval.json"))
args = ap.parse_args()
n = lambda s: " ".join(str(s).lower().split())
A = json.load(open(AUD / "data/locomo10.json"))
bad = {(A[int(e["question_id"].split("_")[1])]["sample_id"], n(e["question"]))
       for e in json.load(open(AUD / "errors.json")) if e["error_type"] != "WRONG_CITATION"}
L = json.load(open(REPO / "src/data/locomo/locomo10.json"))
for c in L:
    if c["sample_id"] in TEST:
        continue
    before = len(c["qa"])
    c["qa"] = [q for q in c["qa"] if (c["sample_id"], n(q["question"])) not in bad]
    print(f"{c['sample_id']}: {before} -> {len(c['qa'])} QAs (dropped {before - len(c['qa'])})")
json.dump(L, open(args.out, "w"), indent=2, ensure_ascii=False)
print("wrote", args.out)
