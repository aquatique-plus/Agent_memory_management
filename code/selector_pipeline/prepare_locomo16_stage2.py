#!/usr/bin/env python3
"""Build the renumbered Stage 2 LoCoMo dataset and its parquet splits."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path


ROOT = Path("/nfs/roberts/scratch/cpsc4880/cpsc4880_hw627/memory2/data/locomo")
SOURCE_JSON = ROOT / "locomo10.json"
RENUMBERED_JSON = ROOT / "locomo16_stage2_renumbered.json"
OUTPUT_DIR = ROOT / "processed_stage2"

SESSIONS = {
    "conv-43": [1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 15, 18, 19, 24, 27],
    "conv-47": [1, 2, 3, 4, 5, 6, 7, 8, 13, 16, 17, 18, 19, 23, 24, 29],
    "conv-44": [1, 2, 3, 4, 5, 6, 7, 8, 10, 13, 14, 19, 23, 25, 26, 27],
    "conv-26": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 16, 17, 18],
    "conv-30": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 17],
    "conv-41": [1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 19, 21, 27, 30, 31],
    "conv-42": [1, 2, 3, 4, 5, 6, 7, 8, 11, 14, 16, 17, 18, 19, 21, 28],
    "conv-48": [1, 2, 3, 4, 5, 6, 7, 8, 12, 15, 16, 19, 22, 23, 28, 29],
    "conv-49": [1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 14, 21, 22, 23, 24],
    "conv-50": [1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 15, 16, 23, 25, 28, 30],
}

EXPECTED_QA_COUNTS = {
    "conv-43": 99,
    "conv-47": 93,
    "conv-44": 71,
    "conv-26": 134,
    "conv-30": 75,
    "conv-41": 80,
    "conv-42": 104,
    "conv-48": 129,
    "conv-49": 110,
    "conv-50": 87,
}

SESSION_KEY_RE = re.compile(r"^session_(\d+)(.*)$")
DIA_ID_RE = re.compile(r"^D(\d+):(\d+)$")


def _remap_dia_id(value: object, session_map: dict[int, int]) -> str | None:
    match = DIA_ID_RE.fullmatch(str(value))
    if match is None:
        return None
    old_session, dialogue_id = map(int, match.groups())
    new_session = session_map.get(old_session)
    if new_session is None:
        return None
    return f"D{new_session}:{dialogue_id}"


def _transform_conversation(
    conversation: dict, selected_sessions: list[int], session_map: dict[int, int]
) -> dict:
    transformed = {
        key: value
        for key, value in conversation.items()
        if not SESSION_KEY_RE.match(key)
    }
    for old_session in selected_sessions:
        new_session = session_map[old_session]
        for suffix in ("_date_time", ""):
            old_key = f"session_{old_session}{suffix}"
            if old_key not in conversation:
                if suffix == "":
                    raise KeyError(f"missing conversation key {old_key!r}")
                continue
            value = conversation[old_key]
            if suffix == "":
                if not isinstance(value, list):
                    raise TypeError(f"{old_key!r} must contain a list of turns")
                remapped_turns = []
                for turn in value:
                    remapped_turn = dict(turn)
                    old_dia_id = remapped_turn.get("dia_id")
                    if old_dia_id is not None:
                        new_dia_id = _remap_dia_id(old_dia_id, session_map)
                        if new_dia_id is None:
                            raise ValueError(
                                f"invalid or unselected dia_id {old_dia_id!r} "
                                f"in {old_key!r}"
                            )
                        remapped_turn["dia_id"] = new_dia_id
                    remapped_turns.append(remapped_turn)
                value = remapped_turns
            transformed[f"session_{new_session}{suffix}"] = value
    return transformed


def _transform_sample(sample: dict) -> tuple[dict, int, int]:
    sample_id = sample["sample_id"]
    selected_sessions = SESSIONS[sample_id]
    session_map = {
        old_session: new_session
        for new_session, old_session in enumerate(selected_sessions, start=1)
    }
    conversation = sample["conversation"]

    available_sessions = {
        int(match.group(1))
        for key in conversation
        if (match := re.fullmatch(r"session_(\d+)", key)) is not None
    }
    missing = sorted(set(selected_sessions) - available_sessions)
    if missing:
        raise ValueError(f"{sample_id} is missing selected sessions {missing}")

    retained_qas = []
    malformed_evidence_count = 0
    for qa in sample.get("qa", []):
        if str(qa.get("category", "")) == "5":
            continue
        evidence = qa.get("evidence")
        if not isinstance(evidence, list) or not evidence:
            continue
        remapped_evidence = []
        outside_selected_sessions = False
        for evidence_id in evidence:
            mapped_id = _remap_dia_id(evidence_id, session_map)
            if mapped_id is not None:
                remapped_evidence.append(mapped_id)
                continue
            match = DIA_ID_RE.fullmatch(str(evidence_id))
            if match is None:
                malformed_evidence_count += 1
                continue
            outside_selected_sessions = True
            break
        if outside_selected_sessions or not remapped_evidence:
            continue
        remapped_qa = dict(qa)
        remapped_qa["evidence"] = remapped_evidence
        retained_qas.append(remapped_qa)

    if len(retained_qas) != EXPECTED_QA_COUNTS[sample_id]:
        raise ValueError(
            f"{sample_id}: expected {EXPECTED_QA_COUNTS[sample_id]} retained QAs, "
            f"got {len(retained_qas)}"
        )

    transformed = {
        key: value
        for key, value in sample.items()
        if key not in {"conversation", "qa", "event_summary", "observation", "session_summary"}
    }
    transformed["conversation"] = _transform_conversation(
        conversation, selected_sessions, session_map
    )
    transformed["qa"] = retained_qas
    return transformed, len(retained_qas), malformed_evidence_count


def main() -> None:
    source = json.loads(SOURCE_JSON.read_text(encoding="utf-8"))
    samples_by_id = {sample["sample_id"]: sample for sample in source}
    if set(samples_by_id) != set(SESSIONS):
        raise ValueError(
            "source conversations do not match the requested set: "
            f"missing={sorted(set(SESSIONS) - set(samples_by_id))}, "
            f"unexpected={sorted(set(samples_by_id) - set(SESSIONS))}"
        )

    transformed = []
    for sample_id in SESSIONS:
        new_sample, qa_count, malformed_count = _transform_sample(
            samples_by_id[sample_id]
        )
        transformed.append(new_sample)
        print(
            f"{sample_id}: 16 sessions, {qa_count} retained QAs, "
            f"{malformed_count} malformed evidence references dropped"
        )

    RENUMBERED_JSON.write_text(
        json.dumps(transformed, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    sys.path.insert(0, str(ROOT))
    import data_preprocess

    data_preprocess.CREATE_MICRO_TRAIN = False
    data_preprocess.process_locomo10(
        data_path=RENUMBERED_JSON,
        output_dir=OUTPUT_DIR,
    )

    expected_splits = {
        "train": {"conv-43", "conv-47"},
        "val": {"conv-44"},
        "test": {"conv-26", "conv-30", "conv-41", "conv-42", "conv-48", "conv-49", "conv-50"},
    }
    for split_name, expected_ids in expected_splits.items():
        rows = json.loads(
            (OUTPUT_DIR / f"{split_name}.json").read_text(encoding="utf-8")
        )
        actual_ids = {row["sample_id"] for row in rows}
        if actual_ids != expected_ids:
            raise ValueError(
                f"{split_name} conversation mismatch: expected {sorted(expected_ids)}, "
                f"got {sorted(actual_ids)}"
            )
        rows_by_sample = {}
        for row in rows:
            rows_by_sample.setdefault(row["sample_id"], []).append(row)
        terminal_counts = {}
        for sample_id, sample_rows in rows_by_sample.items():
            sample_rows.sort(key=lambda row: row["chunk_id"])
            chunk_ids = [row["chunk_id"] for row in sample_rows]
            if chunk_ids != list(range(1, 17)):
                raise ValueError(
                    f"{split_name}/{sample_id}: expected chunk IDs 1-16, got {chunk_ids}"
                )
            terminal_counts[sample_id] = len(sample_rows[-1]["qa_pairs"])
        for sample_id in expected_ids:
            if terminal_counts.get(sample_id) != EXPECTED_QA_COUNTS[sample_id]:
                raise ValueError(
                    f"{split_name}/{sample_id}: expected "
                    f"{EXPECTED_QA_COUNTS[sample_id]} terminal QAs, "
                    f"got {terminal_counts.get(sample_id)}"
                )
        print(
            f"{split_name}: {len(rows)} chunks, terminal QA counts {terminal_counts}"
        )

    for split_name in ("train", "val", "test"):
        parquet_path = OUTPUT_DIR / f"{split_name}.parquet"
        if not parquet_path.is_file() or parquet_path.stat().st_size == 0:
            raise FileNotFoundError(f"missing or empty parquet: {parquet_path}")
    print(f"Prepared JSON and parquet splits in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
