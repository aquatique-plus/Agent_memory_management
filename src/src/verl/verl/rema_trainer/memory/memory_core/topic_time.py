"""Topic/time memory entries and time-aware retrieval (rollout.memory_topic_time, REMA_QA_RETRIEVAL=topic_time).

Write side (MemoryManager._handle_insert): every INSERT carries the extractor's `fact` (content) and `topic`
(<= 4 words); assign_time() sets the entry's time:
  1. the fact mentions a time            -> that time, converted to absolute (time_normalize + time_filter._scan);
  2. else candidates = the sentences of the source turn (dia_id) that carry a time (optionally also the other facts
     of the same turn that carry their own time: sibling_timed_facts, off by default); cosine(text-embedding-3-small
     (fact), candidate) for each; the best one at or above `threshold` lends its time;
  3. else                                 -> the session date.
Threshold 0.30 = best accuracy (0.717; always-session-date 0.372; P 0.80, R 0.74) with sentence candidates on 223
facts of an existing bank, gpt-4o labels "same event/episode incl. reactions"
(scripts/analysis/topic_time/calib_threshold.py, calib_pairs_v2.json, key label_episode).

Read side (select_entries), both speakers pooled: the question's absolute time (time_filter.question_intervals)
  - present: candidates = entries whose time overlaps it; top `k_time` (15) of each of 4 rankings:
    sim(question, fact), sim(question, topic), sim(time-stripped question, time-stripped fact),
    sim(time-stripped question, topic); union without duplicates (<= 60).
    No entry overlaps -> handled like a question without time.
  - absent:  top `k_notime` (30) by sim(question, topic) and by sim(question, fact); union (<= 60).
  Options (off by default; env REMA_QA_UNION_STRIPPED=1 / REMA_QA_ACT_DEDUP=1, 2026-12-03):
  - union_stripped: the two time-stripped-question rankings search all entries, not only the time-matched ones
    (time-filtered top 15 x 2 + unfiltered stripped top 15 x 2), so evidence whose time differs from the question's
    (wrong year / day in the question, time assigned to the wrong day) can still be retrieved.
  - act_dedup: among the selected entries, speech-act entries (topic = greeting / goodbye / thanks / encouragement
    ..., is_speech_act) that are adjacent in the bank within one session form a run; only the run's entry with the
    highest similarity is kept (the dropped slots are not refilled).
Answer prompt (render_content): relative time phrases in a fact are replaced by their absolute time with a
preposition ("yesterday" -> "on 7 May 2023", "last month" -> "in May 2023").
"""
from __future__ import annotations

import calendar
import os
import re
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .time_normalize import normalize_relative_time, parse_session_date
from .time_filter import Interval, _scan, question_intervals, time_match

DEFAULT_THRESHOLD = 0.30
_SENT = re.compile(r"(?<=[.!?])\s+")

# ---------------------------------------------------------------- time phrases (for stripping)
_MON = (r"(?:January|February|March|April|May|June|July|August|September|October|November|December|"
        r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)")
_WD = r"(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)"
_SEAS = r"(?:spring|summer|fall|autumn|winter)"
_NUMW = r"(?:\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|a few|few|a couple of|a couple|couple of|several)"
_UNIT = r"(?:days?|weeks?|weekends?|months?|years?)"
_DATE = (rf"(?:\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?{_MON},?\s+\d{{4}}|{_MON}\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}"
         rf"|{_MON}\s+\d{{1,2}}(?:st|nd|rd|th)?(?![\d])|\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?{_MON}"
         rf"|{_MON},?\s+(?:of\s+)?\d{{4}}|{_SEAS}\s+(?:of\s+)?\d{{4}}|(?<![\w-])(?:19\d{{2}}|20[0-4]\d)(?![\w-]))")
_PREP = r"(?:,?\s*(?:as\s+mentioned\s+|as\s+of\s+|mentioned\s+)?(?:on|in|during|by|around|since|before|after|of|from|at)?\s*(?:the\s+)?)"
_STRIP = [
    r"\(\s*[^()]*\d{4}[^()]*\)",  # time_normalize annotations "(15 June 2023)"
    # absolute: "on 4 December, 2023", "in July 2023", "two weeks before August 11, 2023", "summer 2021"
    rf"{_PREP}(?:(?:last|first|second|third|fourth|final)\s+)?(?:(?:{_NUMW}\s+)?{_UNIT}\s+(?:before|after|of)\s+)?"
    rf"(?:the\s+)?(?:(?:early|late|mid-?)\s*)?{_DATE}",
    # relative
    rf"\b(?:{_NUMW}\s+{_UNIT}\s+ago)\b",
    rf"\b(?:last|next|this|past|coming|previous)\s+(?:{_UNIT}|night|{_WD}|{_SEAS})(?:\s+(?:morning|afternoon|evening|night))?\b",
    rf"\b(?:on\s+)?{_WD}(?:\s+(?:morning|afternoon|evening|night))?\b",
    r"\b(?:yesterday|today|tonight|tomorrow)(?:\s+(?:morning|afternoon|evening|night))?\b",
    rf"\b(?:earlier|later)\s+this\s+(?:week|month|year)\b",
    rf"\bin\s+{_NUMW}\s+{_UNIT}\b",
    r"\bthe\s+other\s+day\b",
    r"\b(?:recently|lately|just now)\b",
]
_STRIP_RE = [re.compile(p, re.IGNORECASE) for p in _STRIP]
_REL = "|".join(f"(?:{p})" for p in _STRIP[2:])  # relative phrases only
_REL_ANN_RE = re.compile(rf"(?:\b(?:on|in|at|during|since|around)\s+)?(?:{_REL})\s*\(([^()]*)\)", re.IGNORECASE)
_VAGUE_RE = re.compile(r"\b(?:recently|lately|just now|the other day)\b", re.IGNORECASE)


def strip_time(text: str) -> str:
    """Remove time phrases -> event-only text for embedding."""
    if not text:
        return text
    t = text
    for rx in _STRIP_RE:
        t = rx.sub(" ", t)
    t = re.sub(r"\s{2,}", " ", t)
    t = re.sub(r"\s+([?,.!])", r"\1", t)
    t = re.sub(r"^[\s,]+|[\s,]+$", "", t)
    return t or text


# ---------------------------------------------------------------- write side
def text_intervals(text: str, session_time: Optional[str]) -> List[Interval]:
    """Absolute intervals of the time expressions in `text` (relative ones resolved against session_time)."""
    ref = parse_session_date(session_time)
    if not text or ref is None:
        return []
    t, _ = normalize_relative_time(text, session_time)
    return _scan(t, ref)


def fmt_intervals(ivs: List[Interval]) -> str:
    out = []
    for a, b in ivs:
        if a == b:
            s = f"{a.day} {calendar.month_name[a.month]} {a.year}"
        elif a.day == 1 and a.month == 1 and b.month == 12 and b.day == 31 and a.year == b.year:
            s = str(a.year)
        elif a.day == 1 and a.year == b.year and a.month == b.month and b.day == calendar.monthrange(b.year, b.month)[1]:
            s = f"{calendar.month_name[a.month]} {a.year}"
        else:
            s = (f"{a.day} {calendar.month_name[a.month]} {a.year} - "
                 f"{b.day} {calendar.month_name[b.month]} {b.year}")
        out.append(s)
    return "; ".join(dict.fromkeys(out))


def assign_time(fact: str, turn_text: Optional[str], session_time: str, embed_batch,
                threshold: float = DEFAULT_THRESHOLD, sibling_timed_facts=None) -> Dict[str, Any]:
    """-> {"time": str, "time_ivs": [[iso, iso], ...], "time_source": "fact" | "sentence" | "sibling_fact" | "session",
           "time_sim": float}
    embed_batch(list[str]) -> list[np.ndarray] (Memory._get_embeddings_batch: OpenAI text-embedding-3-small, cached).
    sibling_timed_facts: [(fact text, intervals)] of the same turn's other facts that carry their own time."""
    ivs = text_intervals(fact, session_time)
    src, sim = "fact", None
    if not ivs:
        timed = [(s, v, "sentence") for s in _SENT.split((turn_text or "").strip()) if s
                 for v in [text_intervals(s, session_time)] if v]
        timed += [(f, v, "sibling_fact") for f, v in (sibling_timed_facts or []) if v]
        if timed:
            vecs = embed_batch([fact] + [s for s, _, _ in timed])
            f = vecs[0] / (np.linalg.norm(vecs[0]) or 1.0)
            sims = [float(f @ (v / (np.linalg.norm(v) or 1.0))) for v in vecs[1:]]
            j = int(np.argmax(sims))
            sim = sims[j]
            if sim >= threshold:
                ivs, src = timed[j][1], timed[j][2]
    if not ivs:
        d = parse_session_date(session_time)
        ivs, src = ([(d, d)] if d else []), "session"
    return {"time": fmt_intervals(ivs) if ivs else (session_time or ""),
            "time_ivs": [[a.isoformat(), b.isoformat()] for a, b in ivs],
            "time_source": src, "time_sim": sim}


def time_phrase(ivs: List[Interval]) -> str:
    """Intervals -> prepositional phrase: 'on 7 May 2023', 'in May 2023', 'in 2022', 'between 9 June 2023 and 16 June 2023'."""
    out = []
    for a, b in ivs:
        s = fmt_intervals([(a, b)])
        if a == b:
            out.append(f"on {s}")
        elif " - " in s:
            x, y = s.split(" - ")
            out.append(f"between {x} and {y}")
        else:
            out.append(f"in {s}")
    return " or ".join(dict.fromkeys(out))


def render_content(entry: Dict[str, Any], keep_relative: bool = False) -> str:
    """Fact text for the answer prompt: every relative time phrase is replaced by its absolute time with a
    preposition (resolved against the entry's session date); vague ones ("recently", "lately", "the other day",
    "just now") become "shortly before <entry time>"; phrases the rules cannot resolve stay as they are.
    keep_relative=True (2026-12-03): keep the original phrase and add the absolute time in parentheses instead
    ("ten years ago (2013)", "recently (shortly before 20 October 2023)")."""
    content = entry.get("content") or ""
    st = entry.get("session_time")
    ref = parse_session_date(st)
    if not content or ref is None:
        return content
    t, _ = normalize_relative_time(content, st)
    if keep_relative:
        own = entry_intervals(entry)
        if own:
            t = _VAGUE_RE.sub(lambda m: f"{m.group(0)} (shortly before {fmt_intervals(own)})", t)
        return re.sub(r"\s{2,}", " ", t).strip()

    def _ann(m):
        v = _scan(m.group(1), ref)
        return time_phrase(v) if v else m.group(0)

    t = _REL_ANN_RE.sub(_ann, t)
    own = entry_intervals(entry)
    if own:
        t = _VAGUE_RE.sub(lambda m: "shortly before " + fmt_intervals(own), t)
    t = re.sub(r"\s{2,}", " ", t)
    return re.sub(r"\s+([?,.!])", r"\1", t).strip()


def entry_intervals(entry: Dict[str, Any]) -> List[Interval]:
    ivs = entry.get("time_ivs")
    if ivs:
        return [(date.fromisoformat(a), date.fromisoformat(b)) for a, b in ivs]
    d = parse_session_date(entry.get("session_time"))  # entries written without topic/time
    return [(d, d)] if d else []


# ---------------------------------------------------------------- read side
def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n == 0, 1.0, n)


def _vectors(memory, entries: List[Dict[str, Any]], kind: str) -> np.ndarray:
    """Unit vectors of each entry's topic ('topic'), fact ('fact') or time-stripped fact ('fact_stripped');
    cached on the Memory object per memory_id."""
    cache = memory.__dict__.setdefault("_topic_time_vecs", {})
    texts = []
    for e in entries:
        fact = e.get("content") or ""
        texts.append((e.get("topic") or fact) if kind == "topic" else strip_time(fact) if kind == "fact_stripped" else fact)
    keys = [(kind, e["memory_id"], t) for e, t in zip(entries, texts)]
    miss = [i for i, k in enumerate(keys) if k not in cache]
    if miss:
        for i, v in zip(miss, memory._get_embeddings_batch([texts[i] for i in miss])):
            cache[keys[i]] = _unit(np.asarray(v, dtype=np.float32))
    return np.stack([cache[k] for k in keys]) if keys else np.zeros((0, 1536), dtype=np.float32)


def _topk(memory, entries, query: str, kind: str, k: int, min_sim: float) -> List[Tuple[Dict[str, Any], float]]:
    if not entries or k <= 0:
        return []
    q = _unit(np.asarray(memory._get_embedding(query), dtype=np.float32))
    s = _vectors(memory, entries, kind) @ q
    order = np.argsort(-s)[:k]
    return [(entries[i], float(s[i])) for i in order if s[i] >= min_sim]


_ACT_WORDS = set("encouragement support appreciation acknowledgment acknowledgement congratulations motivation goodbye "
                 "farewell well-wishes wishes gratitude thanks agreement response confirmation inquiry follow-up greeting "
                 "greetings reassurance compliment compliments apology empathy sympathy praise and of mutual continued "
                 "offer encouraging supportive positive feedback future communication check-in catch-up".split())
_ACT_STEMS = re.compile(r"greet|goodbye|farewell|bye|well-wish|thank|congrat|apolog|compliment|check-in|catch(ing)? up")


def is_speech_act(topic) -> bool:
    """Topic names a speech act rather than content: every word in _ACT_WORDS ("support and encouragement", not
    "family support") or one of _ACT_STEMS (greeting, goodbye, thanks, congratulations, ...)."""
    t = str(topic or "").lower().strip()
    return bool(t) and (all(w in _ACT_WORDS for w in t.split()) or bool(_ACT_STEMS.search(t)))


def _act_runs(memory) -> Dict[str, int]:
    """memory_id -> run id for speech-act entries; a run = speech-act entries adjacent in the bank, same session."""
    runs, rid, prev = {}, -1, None
    for m in memory.memories:
        if is_speech_act(m.get("topic")):
            if prev is None or prev.get("session_id") != m.get("session_id"):
                rid += 1
            runs[m["memory_id"]] = rid
            prev = m
        else:
            prev = None
    return runs


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "0").lower() in ("1", "true", "yes")


def select_entries(memory, speakers: List[str], question: str, k_time: int = 15, k_notime: int = 30,
                   min_sim: float = 0.0, use_time: bool = True, union_stripped: Optional[bool] = None,
                   act_dedup: Optional[bool] = None) -> Tuple[List[Tuple[Dict[str, Any], float]], Dict[str, Any]]:
    """-> ([(entry, best_sim)], info). Entries of both speakers pooled; order = first ranking, then second.
    use_time=False: never filter by time (every question takes the top k_notime by topic + top k_notime by fact).
    union_stripped / act_dedup: see the module docstring; None = env REMA_QA_UNION_STRIPPED / REMA_QA_ACT_DEDUP."""
    union_stripped = _env_flag("REMA_QA_UNION_STRIPPED") if union_stripped is None else union_stripped
    act_dedup = _env_flag("REMA_QA_ACT_DEDUP") if act_dedup is None else act_dedup
    items = [m for m in memory.memories if m.get("speaker") in speakers]
    q_ivs = question_intervals(question) if use_time else []
    cand = [m for m in items if time_match(q_ivs, entry_intervals(m))] if q_ivs else []
    if cand:
        qs = strip_time(question)
        pool_s = items if union_stripped else cand
        hits = (_topk(memory, cand, question, "fact", k_time, min_sim) + _topk(memory, cand, question, "topic", k_time, min_sim)
                + _topk(memory, pool_s, qs, "fact_stripped", k_time, min_sim) + _topk(memory, pool_s, qs, "topic", k_time, min_sim))
        mode = "time"
    else:
        hits = _topk(memory, items, question, "topic", k_notime, min_sim) + _topk(memory, items, question, "fact", k_notime, min_sim)
        mode = "notime_fallback" if q_ivs else "notime"
    best: Dict[str, Tuple[Dict[str, Any], float]] = {}
    for e, s in hits:
        if e["memory_id"] not in best or s > best[e["memory_id"]][1]:
            best[e["memory_id"]] = (e, s)
    n_act_dropped = 0
    if act_dedup:
        runs, keep = _act_runs(memory), {}
        for mid, (e, s) in best.items():
            r = runs.get(mid)
            if r is not None and (r not in keep or s > best[keep[r]][1]):
                keep[r] = mid
        drop = {mid for mid in best if mid in runs and keep[runs[mid]] != mid}
        n_act_dropped = len(drop)
        best = {mid: v for mid, v in best.items() if mid not in drop}
    return list(best.values()), {"mode": mode, "n_candidates": len(cand) if q_ivs else len(items), "n_selected": len(best),
                                 "n_act_dropped": n_act_dropped}


def warm_vectors(memory) -> None:
    """Embed topic / fact / time-stripped fact of every entry once (before multi-threaded QA)."""
    if memory is not None and getattr(memory, "memories", None):
        for kind in ("topic", "fact", "fact_stripped"):
            _vectors(memory, memory.memories, kind)


def fact_topic_hits(memory, speakers: List[str], question: str, evidence, k: int = 30, min_sim: float = 0.0,
                    peak_n: int = 10) -> Optional[Dict[str, float]]:
    """Retrieval-side signal for the fact/topic reward: share of evidence dia_ids carried by the top k entries by
    question vs fact (fact_hit) and by question vs topic (topic_hit), both speakers pooled, no time filter; and the
    fact-ranking peak = top1 - mean(rank 2..peak_n) (no similarity floor). None if the question has no evidence."""
    ev = set(evidence or [])
    items = [m for m in memory.memories if m.get("speaker") in speakers]
    if not ev or not items:
        return None
    q = _unit(np.asarray(memory._get_embedding(question), dtype=np.float32))
    out = {}
    for kind in ("fact", "topic"):
        s = _vectors(memory, items, kind) @ q
        order = [i for i in np.argsort(-s)[:k] if s[i] >= min_sim]
        got = {d for i in order for d in items[i].get("dia_ids", [])}
        out[f"{kind}_hit"] = len(ev & got) / len(ev)
        if kind == "fact":
            top = np.sort(s)[::-1][:peak_n]
            out["peak"] = float(top[0] - top[1:].mean()) if len(top) > 1 else 0.0
    return out


_AC_STOP = set("the a an of to in on and or is was were for with at by from her his their she he they it that this be as "
               "i my me you your what when where who how did does do which".split())


def _ac_words(text) -> set:
    return {w for w in re.findall(r"[a-z0-9]+", str(text).lower()) if w not in _AC_STOP}


def answer_coverage(memory, speakers: List[str], question: str, gold, evidence, k_time: int = 15, k_notime: int = 30,
                    min_sim: float = 0.0, use_time: bool = True) -> Optional[Dict[str, float]]:
    """Answer-detail reward signal: share of the gold answer's content words (stop words removed) found in the
    rendered content of the retrieved entries that carry an evidence dia_id (same retrieval as the QA prompt:
    select_entries). None if the question has no evidence or the gold has no content word."""
    ev = set(evidence or [])
    g = _ac_words(gold)
    if not ev or not g:
        return None
    hits, _ = select_entries(memory, speakers, question, k_time=k_time, k_notime=k_notime, min_sim=min_sim,
                             use_time=use_time)
    ev_entries = [e for e, _ in hits if ev & set(e.get("dia_ids", []))]
    got = set().union(*(_ac_words(render_content(e)) for e in ev_entries)) if ev_entries else set()
    return {"coverage": len(g & got) / len(g), "ev_retrieved": float(bool(ev_entries))}
