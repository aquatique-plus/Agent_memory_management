"""Merge FSDP actor shards (model_world_size_N_rank_*.pt) into a bf16 HF model.
usage: python convert_ckpt.py <actor_dir> <out_dir>
"""
import glob
import os
import shutil
import sys
from collections import defaultdict

import torch
import torch.distributed.tensor  # noqa: F401  (DTensor unpickling)
from transformers import AutoConfig, AutoModelForCausalLM

actor_dir, out_dir = sys.argv[1], sys.argv[2]
hf_dir = os.path.join(actor_dir, "huggingface")
shards = sorted(glob.glob(os.path.join(actor_dir, "model_world_size_*_rank_*.pt")))
world = int(shards[0].split("world_size_")[1].split("_")[0])
assert len(shards) == world, shards
state = defaultdict(list)
for r in range(world):
    p = os.path.join(actor_dir, f"model_world_size_{world}_rank_{r}.pt")
    print("loading", p, flush=True)
    sd = torch.load(p, map_location="cpu", weights_only=False)
    for k, v in sd.items():
        state[k].append(v.to_local() if hasattr(v, "to_local") else v)
    del sd
merged = {k: torch.cat(v, dim=0).to(torch.bfloat16) for k, v in state.items()}
del state
config = AutoConfig.from_pretrained(hf_dir)
config.torch_dtype = torch.bfloat16
model = AutoModelForCausalLM.from_config(config, torch_dtype=torch.bfloat16)
missing, unexpected = model.load_state_dict(merged, strict=False)
missing = [m for m in missing if "lm_head" not in m or not config.tie_word_embeddings]
assert not missing and not unexpected, (missing, unexpected)
if config.tie_word_embeddings:
    model.tie_weights()
os.makedirs(out_dir, exist_ok=True)
model.save_pretrained(out_dir, max_shard_size="5GB", safe_serialization=True)
for f in os.listdir(hf_dir):
    if f.startswith(("tokenizer", "vocab", "merges", "special_tokens", "generation_config", "added_tokens")):
        shutil.copy(os.path.join(hf_dir, f), out_dir)
print("saved", out_dir, sorted(os.listdir(out_dir)), flush=True)
