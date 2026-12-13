"""Local rollouts for the session allocator (no suffix replay).

Every chosen (conversation, session) is regenerated k times from the SAME global
memory snapshot, sampled normally (never greedy), and scored at once on all
questions available at that session:

    reward_b = w * QA(this session) + (1 - w) * QA(earlier sessions)   minus the group mean
"""

from __future__ import annotations

import copy
import json
import os
import uuid
from typing import List, Mapping, Sequence, Tuple

import numpy as np
import torch
from verl import DataProto
from verl.workers.reward_manager.rema import take_qa_scores

from .allocation import branch_reward, question_matrix, split_scores, subsample_previous


def reroll_sessions(
    trainer,
    epoch_batches,
    requests: Sequence[Tuple[object, int]],
    epoch: int,
    role_meta: Mapping,
    k: int,
    session_weight: float,
) -> Tuple[List[tuple], List[dict]]:
    """requests: [(GlobalPathway, session_id)]. Returns (trajectories, records)."""
    from .separated_trainer import (
        _generation_batch,
        _pathway_session_rows,
        _positive_int,
        _successful_update_ratio,
    )

    if k < 2:
        raise ValueError("a comparison group needs at least 2 branches")
    if not requests:
        return [], []
    keys = [(str(p.conversation_id), int(s)) for p, s in requests]
    if len(set(keys)) != len(keys):
        # snapshots are keyed by (conversation, chunk, branch) under one suffix
        raise ValueError("each (conversation, session) may be requested only once")

    branch_ids = list(range(k))
    # REMA_REROLL_PREV_QA=N: a reroll answers all of its own session's questions and at most N of the
    # earlier sessions' (they weigh 1 - session_weight in the reward). 0 (default) = all of them.
    prev_qa_cap = int(os.environ.get("REMA_REROLL_PREV_QA", "0"))
    suffix = f"alloc_{epoch}_{uuid.uuid4().hex}"
    parts = []
    for pathway, session_id in requests:
        path_key, rows, chunk = _pathway_session_rows(epoch_batches, pathway, session_id)
        entry, row_idx = rows[chunk]
        prompt = copy.deepcopy(entry["prompt"].select_idxs([row_idx]))
        if prev_qa_cap > 0:
            # all of this session's questions, a fixed sample of the earlier ones (same for all k branches)
            qas = json.loads(prompt.non_tensor_batch["qa_pairs_json"][0])
            kept = subsample_previous(qas, int(session_id), prev_qa_cap,
                                      f"{path_key[0]}|{session_id}|{epoch}")
            prompt.non_tensor_batch["qa_pairs_json"] = np.asarray([json.dumps(kept)], dtype=object)
        prompt = prompt.repeat(repeat_times=k, interleave=True)
        prompt.batch["source_rollout_idx"] = torch.tensor([path_key[1]] * k, dtype=torch.long)
        prompt.batch["rollout_idx"] = torch.tensor(branch_ids, dtype=torch.long)
        prompt.meta_info = copy.deepcopy(prompt.meta_info)
        prompt.meta_info.update(role_meta)
        prompt.meta_info["memory_snapshot_suffix"] = suffix
        prompt.meta_info["memory_load_snapshot_suffix"] = ""
        prompt.non_tensor_batch["uid"] = np.asarray(
            [f"{suffix}_{path_key[0]}_{session_id}"] * k, dtype=object
        )
        parts.append(prompt)

    batch = DataProto.concat(parts) if len(parts) > 1 else parts[0]
    batch.meta_info = copy.deepcopy(batch.meta_info)
    gen_batch = _generation_batch(batch)
    gen_batch.meta_info = copy.deepcopy(gen_batch.meta_info)
    if gen_batch.meta_info.get("do_sample", True) is not True:
        raise ValueError("local rollouts must be sampled; do_sample=False gives identical branches")
    complete = batch.union(trainer.multi_turn_generate_sequences(gen_batch))
    complete.meta_info = copy.deepcopy(complete.meta_info)
    complete.meta_info["mask_unfinished_reward"] = (
        trainer.config.reward_model.mask_unfinished_reward
    )
    complete.meta_info["use_format_reward"] = trainer.config.reward_model.get(
        "use_format_reward", False
    )
    trainer.reward_fn(
        complete,
        compression_penalty=float(trainer.config.trainer.get("compression_penalty", 0.0)),
    )

    trajectories, records = [], []
    for index, (pathway, session_id) in enumerate(requests):
        rows = [index * k + b for b in branch_ids]
        sub = complete.select_idxs(rows)
        sub.meta_info = copy.deepcopy(complete.meta_info)
        chunk_id = _positive_int(sub.non_tensor_batch["chunk_id"][0], "chunk_id")
        branches = [
            take_qa_scores(
                conv_id=str(pathway.conversation_id), chunk_id=chunk_id, epoch=epoch,
                index=b, snapshot_suffix=suffix,
            )
            for b in branch_ids
        ]
        matrix = question_matrix(branches)
        parts_ = [split_scores(rows_, session_id) for rows_ in branches]
        mixes = [branch_reward(own, other, session_weight) for own, other in parts_]
        mean = sum(mixes) / k
        ratios = [_successful_update_ratio(sub, b) for b in branch_ids]
        stats = [
            {"qa_mix": mixes[b], "update_ratio": ratios[b], "bonus": 0.0} for b in branch_ids
        ]
        trajectories.append((sub, [m - mean for m in mixes], session_id, stats))
        records.append({
            "conversation_id": str(pathway.conversation_id),
            "session_id": int(session_id),
            "pathway_id": str(pathway.pathway_id),
            "branch_reward": mixes,
            "branch_session_qa": [sum(o) / len(o) if o else None for o, _ in parts_],
            "branch_previous_qa": [sum(p) / len(p) if p else None for _, p in parts_],
            "branch_update_ratio": ratios,
            "session_questions": len(parts_[0][0]),
            "previous_questions": len(parts_[0][1]),
            "question_scores": matrix,
            "question_is_session": {
                row["qa_id"]: session_id in row["sessions"] for row in branches[0]
            },
        })
    return trajectories, records
