"""End-of-session memory consolidation (opt-in, REMA_CONSOLIDATE=1).

After all turns of a session, before the snapshot is cached:
  1. delete pure dialogue-act entries (greetings, thanks, "asked ...", goodbyes) that carry no fact;
  2. merge near-duplicates: entries of the same speaker whose content words overlap with Jaccard >= threshold
     (REMA_CONSOLIDATE_JACCARD, default 0.5). The longest entry is kept and inherits the dia_ids and mention
     history of the others, which are deleted. The kept text is unchanged, so no new embedding is needed.
     REMA_CONSOLIDATE_MODE=contain: merge only entries whose content words are covered >= REMA_CONSOLIDATE_CONTAIN
     (default 0.8) by the kept entry, so a merge never drops a distinct detail (Jaccard merges lost >= 2 content
     words in ~1/3 of merges; results_fact_extraction/RESULTS.md Result V).
Only entries touched in the latest session are compared against the rest (token inverted index), so the cost per
session stays small. Thresholds match memr2_runs/tools/update_delete_audit.py, where this cut 3-16% of memory with
no loss of gold-answer retention.
"""
import os
import re
from collections import defaultdict

_STOP = set("a an the of to in on at for and or is was were be been with by from as it its that this he she they "
            "her his their them him i you we my our your speaker said says told asked shared thinks feels felt really "
            "very also just like much lot new great good nice".split())
_CHATTER = re.compile(
    r"\b(greet(s|ed)?|said (hi|hello|bye|goodbye)|says (hi|hello|bye|goodbye)|bid farewell|goodbye|"
    r"thank(s|ed)?\b|appreciat(es|ed)|asked (how|what|if|whether|about|why|where|when|who)|"
    r"asks (how|what|if|whether|about|why|where|when|who)|wonders (what|how|if)|"
    r"is (glad|happy|excited) to hear|was (glad|happy) to hear|complimented|compliments|"
    r"looks forward to (hearing|catching up|talking)|wishe[sd]? .* (luck|well)|"
    r"said it was (nice|great|good) (to|talking|chatting))\b", re.I)
_PUNCT = re.compile(r"[^a-z0-9 ]")


def _content_tokens(text):
    words = _PUNCT.sub(" ", str(text).lower()).split()
    return {w for w in words if w not in _STOP and len(w) > 2}


def enabled():
    return os.environ.get("REMA_CONSOLIDATE", "0").strip() == "1"


def consolidate(memory, session_id=None, jaccard=None, verbose=False):
    """Consolidate `memory` in place. Returns (n_chatter_deleted, n_duplicates_merged)."""
    if jaccard is None:
        jaccard = float(os.environ.get("REMA_CONSOLIDATE_JACCARD", "0.5"))
    contain = os.environ.get("REMA_CONSOLIDATE_MODE", "jaccard") == "contain"
    cover = float(os.environ.get("REMA_CONSOLIDATE_CONTAIN", "0.8"))
    mems = memory.memories
    if not mems:
        return 0, 0
    if session_id is None:
        session_id = max((m.get("last_session_id") or m.get("session_id") or 0) for m in mems)
    recent = lambda m: (m.get("last_session_id") or m.get("session_id") or 0) >= session_id

    # 1. pure chatter written in this session
    drop = [m["memory_id"] for m in mems
            if recent(m) and _CHATTER.search(m.get("content", "")) and len(_content_tokens(m.get("content", ""))) <= 6]
    for mid in drop:
        memory.delete(mid)

    # 2. near-duplicates: recent entries vs. all entries of the same speaker
    # PROFILE entries (REMA_PROFILE=1) are lists maintained by UPDATE: never merged with or into event entries
    toks = {m["memory_id"]: (set() if m.get("content", "").startswith("PROFILE ") else _content_tokens(m.get("content", "")))
            for m in memory.memories}
    index = defaultdict(set)  # (speaker, token) -> memory_ids
    for m in memory.memories:
        for t in toks[m["memory_id"]]:
            index[(m.get("speaker"), t)].add(m["memory_id"])
    by_id = {m["memory_id"]: m for m in memory.memories}
    absorbed = set()
    merged = 0
    for m in list(memory.memories):
        a = m["memory_id"]
        if a in absorbed or not recent(m) or len(toks[a]) < 2:
            continue
        cand = defaultdict(int)
        for t in toks[a]:
            for b in index[(m.get("speaker"), t)]:
                if b != a and b not in absorbed:
                    cand[b] += 1
        if contain:
            cluster = [a] + [b for b, inter in cand.items()
                             if inter >= 2 and len(toks[b]) >= 2 and inter / min(len(toks[a]), len(toks[b])) >= cover]
        else:
            cluster = [a] + [b for b, inter in cand.items()
                             if inter >= 2 and len(toks[b]) >= 2 and inter / len(toks[a] | toks[b]) >= jaccard]
        if len(cluster) < 2:
            continue
        keep = max(cluster, key=lambda x: len(by_id[x].get("content", "")))
        if contain:  # only absorb entries the kept one actually covers
            kt = toks[keep]
            cluster = [x for x in cluster if x == keep or len(toks[x] & kt) / len(toks[x]) >= cover]
            if len(cluster) < 2:
                continue
        km = by_id[keep]
        for x in cluster:
            if x == keep:
                continue
            xm = by_id[x]
            for d in xm.get("dia_ids", []):
                if d not in km.setdefault("dia_ids", []):
                    km["dia_ids"].append(d)
            seen = {(h.get("dia_id"), h.get("session_id")) for h in km.setdefault("mention_history", [])}
            for h in xm.get("mention_history", []):
                if (h.get("dia_id"), h.get("session_id")) not in seen:
                    km["mention_history"].append(h)
            if xm.get("first_session_id") is not None and (km.get("first_session_id") is None or
                                                          xm["first_session_id"] < km["first_session_id"]):
                km["first_session_id"], km["first_session_time"] = xm["first_session_id"], xm.get("first_session_time")
            absorbed.add(x)
        for x in cluster:
            if x != keep:
                memory.delete(x)
                merged += 1
    if verbose:
        print(f"[consolidate] session {session_id}: deleted {len(drop)} chatter, merged {merged} duplicates, "
              f"{len(memory.memories)} entries left")
    return len(drop), merged
