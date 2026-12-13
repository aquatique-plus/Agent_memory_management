"""U labels of the training sessions, asked once per run from the local answer server."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from .signals import label_sessions


def collect_sessions(epoch_batches) -> dict:
    """conversation -> session id -> dialogue turns (each session once)."""
    out: dict = {}
    for entry in epoch_batches:
        rows = entry["prompt"].non_tensor_batch
        for conv, sid, turns in zip(rows["sample_id"], rows["session_id"], rows["turns_json"]):
            if isinstance(turns, str):
                turns = json.loads(turns)
            out.setdefault(str(conv), {})[int(sid)] = list(turns)
    return out


def _ask(prompt: str, seed: int) -> str:
    from verl.rema_trainer.memory.judge_llm import ANSWER_MODEL, answer_clients

    if answer_clients is None:
        raise RuntimeError("U labels need the answer server (ANSWER_PROVIDER)")
    response = answer_clients[seed % len(answer_clients)].chat.completions.create(
        model=ANSWER_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
        seed=seed,
        max_tokens=8192,
        timeout=600,
    )
    return response.choices[0].message.content or ""


def session_update_shares(epoch_batches, path, ask=_ask, max_missing: float = 0.1) -> dict:
    path = Path(path)
    sessions = collect_sessions(epoch_batches)
    want = {(c, s) for c, by in sessions.items() for s in by}
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        items = {(x["conversation_id"], int(x["session_id"])): x for x in saved["sessions"]}
        if set(items) == want:
            print(f"[U] reusing {path}")
            return _shares(items, max_missing)
    start = time.time()
    labels = label_sessions(sessions, ask)
    items = {
        key: {"conversation_id": key[0], "session_id": key[1], **value}
        for key, value in labels.items()
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"sessions": [items[k] for k in sorted(items)]}, ensure_ascii=False, indent=1),
                    encoding="utf-8")
    print(f"[U] labelled {len(items)} sessions in {time.time() - start:.0f}s -> {path}", flush=True)
    return _shares(items, max_missing)


def _shares(items: dict, max_missing: float) -> dict:
    known = {k: x["u"] for k, x in items.items() if x["u"] is not None}
    missing = sorted(set(items) - set(known))
    if len(missing) > max_missing * len(items):
        raise RuntimeError(f"U labels failed for {len(missing)} of {len(items)} sessions: {missing[:5]}")
    if missing:
        print(f"[U] no label for {missing}: counted as average")
        mean = sum(known.values()) / len(known)
        known.update({k: mean for k in missing})
    return known
