"""Deterministic conversion of relative time phrases in extracted facts.

The fact extractor is frozen and keeps phrases such as "yesterday" (or drops
them). Facts are rewritten here, before the memory manager sees them, using the
session date of the dialogue turn they came from:

    yesterday      -> 5 July 2023            last month -> May 2023
    last week      -> the week before 9 June 2023
    last Friday    -> the Friday before 14 September 2022

Week / weekend / weekday phrases stay anchored to the session date on purpose:
they do not name a single day unambiguously. Ambiguous phrases ("recently",
"last winter", "this Friday", ...) are left unchanged.

Pure functions, no model or API calls.
"""

from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Dict, List, Optional, Tuple

MONTHS = [
    "January", "February", "March", "April", "May", "June", "July",
    "August", "September", "October", "November", "December",
]
_MONTH_INDEX = {name.lower(): i + 1 for i, name in enumerate(MONTHS)}
_WEEKDAYS = {
    "mon": "Monday", "monday": "Monday",
    "tue": "Tuesday", "tues": "Tuesday", "tuesday": "Tuesday",
    "wed": "Wednesday", "weds": "Wednesday", "wednesday": "Wednesday",
    "thu": "Thursday", "thur": "Thursday", "thurs": "Thursday", "thursday": "Thursday",
    "fri": "Friday", "friday": "Friday",
    "sat": "Saturday", "saturday": "Saturday",
    "sun": "Sunday", "sunday": "Sunday",
}
_NUMBERS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12,
}

_NUM = r"(?:\d{1,2}|" + "|".join(sorted(_NUMBERS, key=len, reverse=True)) + r")"
_VAGUE = r"(?:a few|few|a couple of|a couple|couple of|several)"
_WD = r"(?:" + "|".join(sorted(_WEEKDAYS, key=len, reverse=True)) + r")"

_PATTERN = re.compile(
    r"\b(?:"
    r"(?P<dby>the day before yesterday)"
    r"|(?P<yest>yesterday(?: (?P<ypart>morning|afternoon|evening|night))?)"
    r"|(?P<lastnight>last night)"
    r"|(?P<tom>tomorrow(?: (?P<tpart>morning|afternoon|evening|night))?)"
    r"|(?P<today>today|tonight|this (?:morning|afternoon|evening))"
    rf"|(?P<ago>(?:about |around )?(?P<agoq>{_VAGUE}|{_NUM}) (?P<agou>day|week|weekend|month|year)s? ago)"
    r"|(?P<rel>(?P<reld>last|next|this|this past|this coming) (?P<relu>week|weekend|month|year))"
    rf"|(?P<wd>(?P<wdd>last|next) (?P<wdn>{_WD}))"
    r"|(?P<season>last (?P<sn>summer|spring))"
    r")\b",
    re.IGNORECASE,
)

_SESSION_TIME = re.compile(
    r"(?P<day>\d{1,2})\s+(?P<month>[A-Za-z]+),?\s+(?P<year>\d{4})"
)
_HAS_ABSOLUTE = re.compile(
    r"\b(?:(?:19|20)\d{2}|"
    r"(?:january|february|march|april|june|july|august|september|october|november|december)\b"
    r"|\d{1,2} may\b|may \d{1,2}\b)",
    re.IGNORECASE,
)
_PREPOSITIONS = {
    "on", "in", "since", "from", "until", "till", "by", "before", "after",
    "of", "for", "during", "to", "over", "at", "through", "throughout", "around",
}
_STOP = {
    "a", "an", "the", "and", "or", "but", "to", "of", "in", "on", "at", "for",
    "with", "is", "was", "are", "were", "be", "been", "it", "its", "this",
    "that", "i", "my", "me", "we", "our", "us", "you", "your", "he", "she",
    "his", "her", "they", "their", "them", "so", "had", "has", "have", "just",
    "really", "very", "also", "as", "by", "from", "about", "some", "got", "get",
    "i'm", "it's", "i've",
}


def parse_session_date(session_time: Optional[str]) -> Optional[date]:
    """'1:56 pm on 8 May, 2023' -> date(2023, 5, 8); None when unparseable."""
    if not isinstance(session_time, str):
        return None
    m = _SESSION_TIME.search(session_time)
    if not m:
        return None
    month = _MONTH_INDEX.get(m.group("month").lower())
    if month is None:
        return None
    try:
        return date(int(m.group("year")), month, int(m.group("day")))
    except ValueError:
        return None


def format_day(d: date) -> str:
    return f"{d.day} {MONTHS[d.month - 1]} {d.year}"


def _format_month(d: date, offset: int) -> str:
    index = d.year * 12 + (d.month - 1) + offset
    return f"{MONTHS[index % 12]} {index // 12}"


def _resolve(m: "re.Match[str]", ref: date) -> Optional[Tuple[str, str]]:
    """(absolute text, preposition) for a match, or None to leave it unchanged."""
    day = format_day(ref)
    if m.group("dby"):
        return format_day(ref - timedelta(days=2)), "on"
    if m.group("yest"):
        part = (m.group("ypart") or "").lower()
        text = format_day(ref - timedelta(days=1))
        return (f"the {part} of {text}" if part else text), "on"
    if m.group("lastnight"):
        return f"the night of {format_day(ref - timedelta(days=1))}", "on"
    if m.group("tom"):
        part = (m.group("tpart") or "").lower()
        text = format_day(ref + timedelta(days=1))
        return (f"the {part} of {text}" if part else text), "on"
    if m.group("today"):
        return day, "on"
    if m.group("ago"):
        quantity = m.group("agoq").lower()
        unit = m.group("agou").lower()
        n = _NUMBERS.get(quantity) if not quantity.isdigit() else int(quantity)
        if n is None:  # vague quantity
            if unit == "year":
                return f"{quantity} years before {ref.year}", ""
            return f"{quantity} {unit}s before {day}", ""
        if unit == "day":
            return format_day(ref - timedelta(days=n)), "on"
        if unit in ("week", "weekend"):
            noun = unit if n == 1 else unit + "s"
            return f"{n} {noun} before {day}", ""
        if unit == "month":
            return _format_month(ref, -n), "in"
        return str(ref.year - n), "in"
    if m.group("rel"):
        direction = re.sub(r"\s+", " ", m.group("reld").lower())
        unit = m.group("relu").lower()
        if direction == "this past":
            direction = "last"
        elif direction == "this coming":
            direction = "next"
        if unit == "month":
            return _format_month(ref, {"last": -1, "this": 0, "next": 1}[direction]), "in"
        if unit == "year":
            return str(ref.year + {"last": -1, "this": 0, "next": 1}[direction]), "in"
        relation = {"last": "before", "this": "of", "next": "after"}[direction]
        preposition = "over" if unit == "weekend" else "in"
        return f"the {unit} {relation} {day}", preposition
    if m.group("wd"):
        name = _WEEKDAYS[m.group("wdn").lower()]
        relation = "before" if m.group("wdd").lower() == "last" else "after"
        return f"the {name} {relation} {day}", "on"
    if m.group("season"):
        # unambiguous only while the named season of this year has not started
        season = m.group("sn").lower()
        start = {"spring": 3, "summer": 6}[season]
        if ref.month < start:
            return f"{season} {ref.year - 1}", "in"
        return None
    return None


def normalize_text(text: str, ref: Optional[date]) -> Tuple[str, int]:
    """Rewrite convertible relative phrases in `text`. Returns (text, #rewritten)."""
    if not text or ref is None:
        return text, 0
    out: List[str] = []
    last_end = 0
    tail: List[str] = []
    count = 0
    for m in _PATTERN.finditer(text):
        resolved = _resolve(m, ref)
        if resolved is None:
            continue
        absolute, preposition = resolved
        count += 1
        after = text[m.end():]
        if after.startswith("'s") or after.startswith("’s"):
            # "yesterday's class": keep the possessive, add the date at the end
            tail.append(absolute)
            continue
        before_words = re.findall(r"[A-Za-z']+", text[:m.start()])
        previous = before_words[-1].lower() if before_words else ""
        lead = "" if (not preposition or previous in _PREPOSITIONS) else preposition + " "
        replacement = lead + absolute
        if m.start() == 0:
            replacement = replacement[0].upper() + replacement[1:]
        out.append(text[last_end:m.start()])
        out.append(replacement)
        last_end = m.end()
    out.append(text[last_end:])
    result = "".join(out)
    for absolute in tail:
        result = _append_time(result, absolute)
    return result, count


def _append_time(text: str, absolute: str) -> str:
    stripped = text.rstrip()
    end = "." if stripped.endswith(".") else ""
    return f"{stripped.rstrip('.')} ({absolute}){end}"


def _content_words(text: str) -> set:
    words = re.findall(r"[a-z0-9']+", text.lower())
    out = set()
    for w in words:
        if w in _STOP or len(w) < 3:
            continue
        for suffix in ("ing", "ed", "es", "s"):
            if w.endswith(suffix) and len(w) - len(suffix) >= 3:
                w = w[: -len(suffix)]
                break
        out.add(w)
    return out


# Facts that state a standing condition carry no event time; never date them.
_STATIVE = {
    "is", "are", "am", "has", "have", "feels", "feel", "wants", "want", "loves",
    "love", "likes", "like", "enjoys", "misses", "thinks", "hopes", "plans",
    "believes", "needs", "finds", "knows", "usually", "always",
}
_WINDOW_WORDS = 14  # words on each side of the time phrase


def _recover_time(fact: str, speaker: str, source: str, ref: date, min_overlap: float) -> Optional[str]:
    """Absolute time dropped by the extractor, taken from the matching source
    sentence. Conservative: past events only, the sentence must contain exactly
    one convertible phrase, and the fact must match the words around it."""
    main = [w.lower() for w in re.findall(r"[A-Za-z']+", fact)[1:5]]
    if any(w in _STATIVE for w in main):
        return None
    fact_words = _content_words(fact) - _content_words(speaker or "")
    if len(fact_words) < 2:
        return None
    best = None
    for sentence in re.split(r"(?<=[.!?])\s+", source):
        matches = [m for m in _PATTERN.finditer(sentence) if _resolve(m, ref) is not None]
        if len(matches) != 1:
            continue
        m = matches[0]
        before = sentence[: m.start()].split()[-_WINDOW_WORDS:]
        after = sentence[m.end():].split()[:_WINDOW_WORDS]
        words = _content_words(" ".join(before + after))
        overlap = len(fact_words & words) / len(fact_words)
        if best is None or overlap > best[0]:
            best = (overlap, _resolve(m, ref)[0])
    if best is None or best[0] < min_overlap:
        return None
    return best[1]


def normalize_facts(
    facts: List[dict],
    turns: List[dict],
    min_overlap: float = 0.5,
) -> Tuple[List[dict], Dict[str, int]]:
    """Return a new fact list with absolute times, plus counters.

    facts: [{"fact", "speaker", "dia_id"}, ...] from the extractor
    turns: the session's dialogue turns (dia_id, text, session_time)
    """
    stats = {"rewritten": 0, "recovered": 0}
    by_id = {t.get("dia_id"): t for t in turns if isinstance(t, dict)}
    default_time = next(
        (t.get("session_time") for t in turns if isinstance(t, dict) and t.get("session_time")),
        None,
    )
    out: List[dict] = []
    for fact in facts:
        if not isinstance(fact, dict) or not isinstance(fact.get("fact"), str):
            out.append(fact)
            continue
        dia_id = fact.get("dia_id")
        if isinstance(dia_id, list):
            dia_id = dia_id[0] if dia_id else None
        turn = by_id.get(dia_id) if isinstance(dia_id, str) else None
        ref = parse_session_date((turn or {}).get("session_time") or default_time)
        if ref is None:
            out.append(fact)
            continue
        text, n = normalize_text(fact["fact"], ref)
        if n:
            stats["rewritten"] += 1
        elif turn is not None and not _PATTERN.search(text) and not _HAS_ABSOLUTE.search(text):
            recovered = _recover_time(
                text, str(fact.get("speaker") or ""), str(turn.get("text") or ""), ref, min_overlap
            )
            if recovered:
                text = _append_time(text, recovered)
                stats["recovered"] += 1
        new_fact = dict(fact)
        new_fact["fact"] = text
        out.append(new_fact)
    return out, stats
