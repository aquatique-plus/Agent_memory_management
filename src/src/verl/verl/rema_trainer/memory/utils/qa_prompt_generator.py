"""
QA prompt generator for question answering with memory.

This module generates prompts for the LLM to answer questions based on
memories from two speakers in a conversation.
"""

from typing import List, Dict, Any, Optional, Tuple
import json
import os
import re
from pathlib import Path
from verl.rema_trainer.memory.memory_core.memory import Memory

# Module-level cache for template files (path -> content)
_TEMPLATE_CACHE: Dict[str, str] = {}


def _temporal_group_key(session_id: Any) -> Tuple[int, int]:
    """Return a stable sort key where known integer session ids come first."""
    if isinstance(session_id, int):
        return (0, session_id)
    return (1, 10**9)


def _turn_pos(dia_id: str) -> Optional[Tuple[int, int]]:
    m = re.match(r"D(\d+):(\d+)", str(dia_id))
    return (int(m.group(1)), int(m.group(2))) if m else None


def _rerank_turns(memory, speaker_name, results, top_k, turn_cap, n_neighbors, keep_all=False):
    """Turn cap and same-session neighbor expansion over a wide similarity-ranked pool (see REMA_QA_TURN_CAP /
    REMA_QA_NEIGHBORS). Returns (memory_dict, score) pairs; top_k entries unless keep_all (token-budget mode)."""
    picked, per_turn = [], {}
    for mem, score in results:
        ids = mem.get("dia_ids") or []
        if turn_cap > 0 and ids and all(per_turn.get(d, 0) >= turn_cap for d in ids):
            continue
        for d in ids:
            per_turn[d] = per_turn.get(d, 0) + 1
        picked.append((mem, score))
    if n_neighbors > 0 and picked:
        chosen = {m["memory_id"] for m, _ in picked[:top_k]}
        by_pos = {}
        for mem in memory.get(speaker=speaker_name):
            for d in mem.get("dia_ids") or []:
                p = _turn_pos(d)
                if p:
                    by_pos.setdefault(p, []).append(mem)
        extra = []
        for mem, score in picked[:n_neighbors]:
            for d in mem.get("dia_ids") or []:
                p = _turn_pos(d)
                if not p:
                    continue
                for off in (-2, -1, 1, 2):
                    for nb in by_pos.get((p[0], p[1] + off), []):
                        if nb["memory_id"] not in chosen:
                            chosen.add(nb["memory_id"])
                            extra.append((nb, score))  # inherits the hit's score so the threshold keeps it
        extra = extra[:max(1, top_k // 3)]  # neighbors take at most a third of the slots
        if extra:
            ids = {e[0]["memory_id"] for e in extra}
            rest = [x for x in picked if x[0]["memory_id"] not in ids]
            head = rest[:top_k - len(extra)]
            picked = head + extra + (rest[len(head):] if keep_all else [])
            return picked
    return picked if keep_all else picked[:top_k]


def _format_compact(memories: List[Dict[str, Any]]) -> str:
    """REMA_QA_FORMAT=compact: one header per session time, then one line per entry (vs JSON with the time per entry)."""
    lines, last = [], None
    for m in memories:
        if m.get("session_time") != last:
            last = m.get("session_time")
            lines.append(f"[{last}]")
        lines.append(f"- {m.get('content')}")
    return "\n".join(lines) if lines else "(none)"


def format_memories_for_speaker(
    memory: Memory,
    speaker_name: str,
    query: str = None,
    top_k: int = 5,
    similarity_threshold: float = 0.3,
    use_similarity: bool = True
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    Format memories for a specific speaker, optionally using similarity search.
    
    Args:
        memory: Memory instance containing all memories
        speaker_name: Name of the speaker to filter memories for
        query: Query string for similarity search (optional)
        top_k: Maximum number of relevant memories to retrieve (default: 5)
        similarity_threshold: Minimum similarity score to include a memory (default: 0.3)
        use_similarity: If True, use similarity search; if False, return all speaker memories (default: True)
        
    Returns:
        List of formatted memory dicts for the speaker without memory_id.
        
    Example output: 
        [
            {
                "session_time": "5:00 pm on 26 August, 2023",
                "content": "Enjoys reading books from various genres"
            }
        ]
    """
    formatted_memories = []
    # Opt-in fixed token budget (REMA_QA_TOKEN_BUDGET = total memory tokens per question, split evenly over the two
    # speakers): retrieve a wide candidate pool, keep the most similar entries until the speaker's budget is used up.
    # Measures information per memory token; unset = original top-k behavior.
    token_budget = int(os.environ.get("REMA_QA_TOKEN_BUDGET", "0") or 0) // 2
    # Opt-in retrieval changes (unset = original behavior):
    #   REMA_QA_TURN_CAP=c   at most c entries per dialogue turn (dia_id); freed slots go to the next-best entries
    #   REMA_QA_NEIGHBORS=n  for the n best hits, add the speaker's entries from the same session within +-2 turns,
    #                        replacing the lowest-ranked entries (at most top_k/3 of them) so the entry count stays top_k
    turn_cap = int(os.environ.get("REMA_QA_TURN_CAP", "0") or 0)
    n_neighbors = int(os.environ.get("REMA_QA_NEIGHBORS", "0") or 0)
    wide = token_budget > 0 or turn_cap > 0 or n_neighbors > 0

    if use_similarity and query:
        # Use memory's search function to find relevant memories
        # Returns List[Tuple[Dict, float]] where tuple is (memory_dict, similarity_score)
        search_results = memory.search(
            query=query,
            speaker=speaker_name,  # Filter by speaker
            top_k=max(top_k, 200) if wide else top_k,
            search_method="text-embedding"
        )
        if turn_cap > 0 or n_neighbors > 0:
            search_results = _rerank_turns(memory, speaker_name, search_results, top_k, turn_cap, n_neighbors,
                                           keep_all=token_budget > 0)
        # Filter by similarity threshold and keep temporal variants separate.
        seen_memory_keys = set()
        candidates = []
        for memory_dict, similarity_score in search_results:
            if similarity_score >= similarity_threshold:
                content = memory_dict.get("content")
                session_time = memory_dict.get("session_time")
                session_id = memory_dict.get("session_id")
                dia_ids = memory_dict.get("dia_ids", [])  # dia_ids is a list of dia_id strings
                # Do not collapse same content across different times.
                memory_key = (content, session_time)
                if memory_key not in seen_memory_keys:
                    seen_memory_keys.add(memory_key)
                    candidates.append({
                        "session_id": session_id,
                        "session_time": session_time,
                        "content": content,
                        "dia_ids": dia_ids,
                        "similarity_score": similarity_score
                    })

        # Group by session to avoid scattered chronology while keeping relevance inside each session.
        if token_budget > 0:
            candidates.sort(key=lambda c: -c.get("similarity_score", 0.0))
            kept, used = [], 0
            for cand in candidates:
                n = len(re.findall(r"\b\w+\b", str(cand.get("content", "")).lower()))
                if used + n > token_budget:
                    if used == 0:  # always keep the best entry
                        kept.append(cand)
                    break
                kept.append(cand)
                used += n
            candidates = kept
        candidates.sort(key=lambda c: (_temporal_group_key(c.get("session_id")), -c.get("similarity_score", 0.0)))
        dia_ids_list = []
        for candidate in candidates:
            formatted_memories.append({
                "session_time": candidate.get("session_time"),
                "content": candidate.get("content")
            })
            for dia_id in candidate.get("dia_ids", []):
                if dia_id not in dia_ids_list:
                    dia_ids_list.append(dia_id)
    else:
        # Fallback: return all memories for this speaker (original behavior)
        all_memories = memory.get()
        speaker_memories = [mem for mem in all_memories if mem.get("speaker") == speaker_name]
        speaker_memories.sort(key=lambda mem: _temporal_group_key(mem.get("session_id")))
        dia_ids_list = []  # Changed from set to list
        for mem in speaker_memories:
            dia_ids = mem.get("dia_ids", []) # dia_ids is a list of dia_id strings
            if dia_ids:  # Only update if dia_ids is not None or empty
                for dia_id in dia_ids:
                    if dia_id not in dia_ids_list:
                        dia_ids_list.append(dia_id)

        # Format the memories
        for mem in speaker_memories:
            formatted_memories.append({
                # "memory_id": mem.get("memory_id"), # Removed memory_id from output
                "session_time": mem.get("session_time"),
                "content": mem.get("content")
            })
    
    return formatted_memories, dia_ids_list


def generate_qa_prompt(
    memory: Memory,
    speaker_1: str,
    speaker_2: str,
    question: str,
    session_time: str = None,
    top_k_per_speaker: int = 5,
    similarity_threshold: float = 0.3,
    use_similarity: bool = True,
    prompt_template_path: Optional[str] = None,
    return_contents: bool = False,
) -> Tuple[str, List[str], List[str]]:
    """
    Generate the complete prompt for question answering based on memories.
    
    Uses similarity search to retrieve only the most relevant memories for each speaker,
    reducing token usage and improving LLM focus on pertinent information.
    
    Args:
        memory: Memory instance containing memories for both speakers
        speaker_1: Name of the first speaker
        speaker_2: Name of the second speaker
        question: Question to answer (used as query for similarity search)
        top_k_per_speaker: Maximum number of relevant memories per speaker (default: 5)
        similarity_threshold: Minimum similarity score to include a memory (default: 0.3)
        use_similarity: If True, use similarity search; if False, include all memories (default: True)
        prompt_template_path: Path to qa.txt template (optional, auto-detects if None)
        
    Returns:
        Tuple of (prompt, speaker_1_dia_ids, speaker_2_dia_ids) where dia_ids are ordered by similarity rank
    """
    # Auto-detect template path if not provided
    if prompt_template_path is None:
        # Look for qa.txt in ../prompts/ relative to this file
        prompt_template_path = Path(__file__).parent.parent / "prompts" / "qa.txt"
    
    # Load the template (cached after first read)
    cache_key = str(prompt_template_path)
    if cache_key not in _TEMPLATE_CACHE:
        with open(prompt_template_path, "r") as f:
            _TEMPLATE_CACHE[cache_key] = f.read()
    template = _TEMPLATE_CACHE[cache_key]
    
    # Get memories for each speaker using similarity search
    speaker_1_memories, speaker_1_dia_ids = format_memories_for_speaker(
        memory=memory,
        speaker_name=speaker_1,
        query=question,
        top_k=top_k_per_speaker,
        similarity_threshold=similarity_threshold,
        use_similarity=use_similarity
    )
    speaker_2_memories, speaker_2_dia_ids = format_memories_for_speaker(
        memory=memory,
        speaker_name=speaker_2,
        query=question,
        top_k=top_k_per_speaker,
        similarity_threshold=similarity_threshold,
        use_similarity=use_similarity
    )
    
    # Convert to JSON strings for better formatting
    if os.environ.get("REMA_QA_FORMAT", "json") == "compact":
        speaker_1_memories_json = _format_compact(speaker_1_memories)
        speaker_2_memories_json = _format_compact(speaker_2_memories)
    else:
        speaker_1_memories_json = json.dumps(speaker_1_memories, indent=2)
        speaker_2_memories_json = json.dumps(speaker_2_memories, indent=2)
    
    # Replace placeholders in template
    prompt = template.replace("{{speaker_1}}", speaker_1)
    prompt = prompt.replace("{{speaker_2}}", speaker_2)
    prompt = prompt.replace("{{speaker_1_memories}}", speaker_1_memories_json)
    prompt = prompt.replace("{{speaker_2_memories}}", speaker_2_memories_json)
    prompt = prompt.replace("{{question}}", question)
    
    # Removed current session_time from qa prompt
    # prompt = prompt.replace("{{session_time}}", session_time)

    # Return separate ordered lists for each speaker to preserve individual rankings
    if return_contents:
        # Also return the content of every memory placed in the prompt (both speakers).
        contents = [m["content"] for m in speaker_1_memories + speaker_2_memories]
        return prompt, speaker_1_dia_ids, speaker_2_dia_ids, contents
    return prompt, speaker_1_dia_ids, speaker_2_dia_ids