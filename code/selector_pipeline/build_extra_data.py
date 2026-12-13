#!/usr/bin/env python3
"""Parquet splits of the extra-question dataset; val and test must stay identical to processed_stage2."""
import json, sys
from pathlib import Path
import pandas as pd

ROOT = Path("/nfs/roberts/scratch/cpsc4880/cpsc4880_hw627/memory2/data/locomo")
src = Path(sys.argv[1])                     # locomo16_stage2_extra.json from gen_extra_qa.py
out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "processed_stage2_extra"
if out.exists():
    sys.exit(f"{out} already exists; remove it first")
sys.path.insert(0, str(ROOT))
import data_preprocess
data_preprocess.CREATE_MICRO_TRAIN = False
data_preprocess.process_locomo10(data_path=src, output_dir=out)

old = ROOT / "processed_stage2"
for split in ("val", "test"):
    a, b = pd.read_parquet(old / f"{split}.parquet"), pd.read_parquet(out / f"{split}.parquet")
    # the questions of a chunk may come out in another order (set iteration): compare as sets
    norm = lambda df: df.assign(
        qa_pairs_json=df.qa_pairs_json.map(
            lambda x: json.dumps(sorted(json.loads(x), key=lambda q: json.dumps(q, sort_keys=True)))),
        speakers=df.speakers.map(lambda x: json.dumps(sorted(map(str, x)))),
    ).reset_index(drop=True)
    if not norm(a).equals(norm(b)):
        sys.exit(f"{split} differs from processed_stage2: refusing to use it")
    print(f"{split}: same chunks and questions as processed_stage2")
a, b = pd.read_parquet(old / "train.parquet"), pd.read_parquet(out / "train.parquet")
for conv in sorted(set(b["sample_id"])):
    last = lambda df: df[df.sample_id == conv].sort_values("chunk_id").iloc[-1]
    n_old, n_new = len(json.loads(last(a)["qa_pairs_json"])), len(json.loads(last(b)["qa_pairs_json"]))
    print(f"train {conv}: {n_old} -> {n_new} questions at the last session")
