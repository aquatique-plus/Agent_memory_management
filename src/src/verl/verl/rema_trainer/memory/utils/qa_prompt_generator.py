"""
QA prompt generator for question answering with memory.

This module generates prompts for the LLM to answer questions based on
memories from two speakers in a conversation.
"""

from typing import List, Dict, Any, Optional, Tuple
import json
import os
from pathlib import Path
from verl.rema_trainer.memory.memory_core.memory import Memory

# Module-level cache for template files (path -> content)
_TEMPLATE_CACHE: Dict[str, str] = {}


def _temporal_group_key(session_id: Any) -> Tuple[int, int]:
    """Return a stable sort key where known integer session ids come first."""
    if isinstance(session_id, int):
        return (0, session_id)
    return (1, 10**9)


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
    
    if use_similarity and query:
        # Use memory's search function to find relevant memories
        # Returns List[Tuple[Dict, float]] where tuple is (memory_dict, similarity_score)
        search_results = memory.search(
            query=query,
            speaker=speaker_name,  # Filter by speaker
            top_k=top_k,
            search_method="text-embedding"
        )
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
    retrieval_query: Optional[str] = None,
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
        query=retrieval_query or question,  # retrieval_query: e.g. date-normalised question (REMA_QA_TIME_NORMALIZE)
        top_k=top_k_per_speaker,
        similarity_threshold=similarity_threshold,
        use_similarity=use_similarity
    )
    speaker_2_memories, speaker_2_dia_ids = format_memories_for_speaker(
        memory=memory,
        speaker_name=speaker_2,
        query=retrieval_query or question,  # retrieval_query: e.g. date-normalised question (REMA_QA_TIME_NORMALIZE)
        top_k=top_k_per_speaker,
        similarity_threshold=similarity_threshold,
        use_similarity=use_similarity
    )
    
    # Convert to JSON strings for better formatting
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

def generate_qa_prompt_topic_time(
    memory: Memory,
    speaker_1: str,
    speaker_2: str,
    question: str,
    k_time: int = 15,
    k_notime: int = 30,
    similarity_threshold: float = 0.0,
    prompt_template_path: Optional[str] = None,
    return_contents: bool = False,
    use_time: bool = True,
    keep_relative_time: Optional[bool] = None,
):
    """QA prompt for topic/time memories (memory_core/topic_time.select_entries): questions with an absolute time
    retrieve among entries whose time overlaps it, top k_time of each of: question vs fact, question vs topic,
    time-stripped question vs time-stripped fact, time-stripped question vs topic; otherwise top k_notime by topic
    and by fact (use_time=False: always the latter). Both speakers pooled, then shown per speaker (qa_topic_time.txt) as {"time", "topic", "content"},
    chronological; content has its relative time phrases replaced by absolute ones (topic_time.render_content)."""
    from verl.rema_trainer.memory.memory_core.topic_time import select_entries, render_content
    # keep_relative_time (default: env REMA_QA_KEEP_RELATIVE=1): content keeps "last month" and adds "(May 2023)"
    # instead of replacing it; uses qa_topic_time_paren.txt, whose CONTEXT says so.
    if keep_relative_time is None:
        keep_relative_time = os.getenv("REMA_QA_KEEP_RELATIVE", "0") == "1"
    if prompt_template_path is None:
        prompt_template_path = Path(__file__).parent.parent / "prompts" / (
            "qa_topic_time_paren.txt" if keep_relative_time else "qa_topic_time.txt")
    cache_key = str(prompt_template_path)
    if cache_key not in _TEMPLATE_CACHE:
        with open(prompt_template_path, "r") as f:
            _TEMPLATE_CACHE[cache_key] = f.read()
    template = _TEMPLATE_CACHE[cache_key]

    hits, info = select_entries(memory, [speaker_1, speaker_2], question, k_time=k_time, k_notime=k_notime,
                                min_sim=similarity_threshold, use_time=use_time)
    per_speaker = {speaker_1: [], speaker_2: []}
    dia_ids = {speaker_1: [], speaker_2: []}
    for e, s in sorted(hits, key=lambda h: -h[1]):  # dia_id order = similarity rank
        for d in e.get("dia_ids", []):
            if d not in dia_ids[e["speaker"]]:
                dia_ids[e["speaker"]].append(d)
    for e, _ in sorted(hits, key=lambda h: ((h[0].get("time_ivs") or [[h[0].get("session_time") or ""]])[0][0],
                                            _temporal_group_key(h[0].get("session_id")))):
        per_speaker[e["speaker"]].append({"time": e.get("time") or e.get("session_time"),
                                          "topic": e.get("topic"), "content": render_content(e, keep_relative=keep_relative_time)})
    prompt = template.replace("{{speaker_1}}", speaker_1)
    prompt = prompt.replace("{{speaker_2}}", speaker_2)
    prompt = prompt.replace("{{speaker_1_memories}}", json.dumps(per_speaker[speaker_1], indent=2))
    prompt = prompt.replace("{{speaker_2_memories}}", json.dumps(per_speaker[speaker_2], indent=2))
    prompt = prompt.replace("{{question}}", question)
    if return_contents:
        contents = [m["content"] for m in per_speaker[speaker_1] + per_speaker[speaker_2]]
        return prompt, dia_ids[speaker_1], dia_ids[speaker_2], contents
    return prompt, dia_ids[speaker_1], dia_ids[speaker_2]
