"""Absolute-time filtering for QA retrieval (rule-based, no LLM).

If a question mentions an absolute time ("on 4 December 2023", "in July 2023", "summer 2021", "in 2023",
"two weeks before August 11, 2023"), only memory entries whose time overlaps it are retrieval candidates.
An entry's time = the absolute times mentioned in its content (after time_normalize, e.g. "yesterday
(15 June 2023)", "last week (the week before 16 June 2023)"); entries that mention none fall back to their
session date. Times are closed date intervals; a match is any overlap.

    question_intervals(question)              -> list of (start, end) or [] (no absolute time)
    memory_intervals(content, session_time)   -> list of (start, end) (never empty if session_time parses)
    time_match(q_ivs, m_ivs)                  -> bool
"""
from __future__ import annotations

import calendar
import re
from datetime import date, timedelta
from typing import List, Optional, Tuple

try:
    from .time_normalize import _MONTH_IDX, _NUM, _NUM_RE, parse_session_date
except ImportError:  # imported as a top-level module (analysis scripts put memory_core on sys.path)
    from time_normalize import _MONTH_IDX, _NUM, _NUM_RE, parse_session_date

Interval = Tuple[date, date]

_MON = r"(January|February|March|April|May|June|July|August|September|October|November|December)"
_ORD = r"(?:st|nd|rd|th)?"
_DAY_DMY = r"(\d{1,2})" + _ORD + r"\s+(?:of\s+)?" + _MON + r",?\s+(\d{4})"          # 4 December, 2023
_DAY_MDY = _MON + r"\s+(\d{1,2})" + _ORD + r",?\s+(\d{4})"                           # December 4, 2023
_YEAR = r"((?:19|20)\d{2})"
_SEASON = r"(spring|summer|fall|autumn|winter)"
_SEASON_MONTHS = {"spring": (3, 5), "summer": (6, 8), "fall": (9, 11), "autumn": (9, 11)}


def _mi(name: str) -> int:
    return _MONTH_IDX[name.lower()]


def _day(d: int, mon: str, y: int) -> Optional[date]:
    try:
        return date(int(y), _mi(mon), int(d))
    except ValueError:
        return None


def _month_iv(y: int, m: int) -> Interval:
    return date(y, m, 1), date(y, m, calendar.monthrange(y, m)[1])


def _year_iv(y: int) -> Interval:
    return date(y, 1, 1), date(y, 12, 31)


def _season_iv(season: str, y: int) -> Interval:
    if season == "winter":                       # winter Y = Dec Y .. Feb Y+1 (time_normalize labels "winter 2023-24")
        return date(y, 12, 1), date(y + 1, 2, calendar.monthrange(y + 1, 2)[1])
    a, b = _SEASON_MONTHS[season]
    return date(y, a, 1), _month_iv(y, b)[1]


def _parse_date_at(s: str) -> Optional[Tuple[date, int, int]]:
    """First full day date in s -> (date, start, end)."""
    best = None
    for pat, order in ((_DAY_DMY, "dmy"), (_DAY_MDY, "mdy")):
        m = re.search(pat, s, re.IGNORECASE)
        if m and (best is None or m.start() < best[1]):
            d = _day(m.group(1), m.group(2), m.group(3)) if order == "dmy" else _day(m.group(2), m.group(1), m.group(3))
            if d:
                best = (d, m.start(), m.end())
    return best


# ---------------------------------------------------------------------------
# Generic scanner: absolute time expressions in text, most specific first; matched spans are masked.
# ---------------------------------------------------------------------------
def _scan(text: str, ref: Optional[date]) -> List[Interval]:
    s = text
    out: List[Interval] = []

    def mask(m):
        nonlocal s
        s = s[:m.start()] + " " * (m.end() - m.start()) + s[m.end():]

    def run(pat, fn):
        for m in list(re.finditer(pat, s, re.IGNORECASE)):
            iv = fn(m)
            if iv:
                out.append(iv)
                mask(m)

    # weekends written by time_normalize: "the weekend of 10-11 June 2023" / "of 30 June 2023-1 July 2023"
    run(r"weekend of (\d{1,2})-(\d{1,2})\s+" + _MON + r",?\s+(\d{4})",
        lambda m: (lambda a, b: (a, b) if a and b else None)(_day(m.group(1), m.group(3), m.group(4)),
                                                             _day(m.group(2), m.group(3), m.group(4))))
    run(r"weekend of " + _DAY_DMY + r"\s*-\s*" + _DAY_DMY,
        lambda m: (lambda a, b: (a, b) if a and b else None)(_day(m.group(1), m.group(2), m.group(3)),
                                                             _day(m.group(4), m.group(5), m.group(6))))
    # relative windows anchored on a date: "the week before D", "the week of D", "a few days before D", ...
    rel = [(r"the week before\s+", lambda d: (d - timedelta(days=7), d)),
           (r"the week after\s+", lambda d: (d, d + timedelta(days=7))),
           (r"the week of\s+", lambda d: (d - timedelta(days=3), d + timedelta(days=3))),
           (r"a few days before\s+", lambda d: (d - timedelta(days=7), d)),
           (r"a few weeks before\s+", lambda d: (d - timedelta(days=35), d)),
           (r"a few months before\s+", lambda d: (d - timedelta(days=120), d))]
    for pre, fn in rel:
        for dp, order in ((_DAY_DMY, "dmy"), (_DAY_MDY, "mdy")):
            def f(m, fn=fn, order=order):
                g = m.groups()
                d = _day(g[0], g[1], g[2]) if order == "dmy" else _day(g[1], g[0], g[2])
                return fn(d) if d else None
            run(pre + dp, f)
    run(r"a few years before\s+" + _YEAR, lambda m: (date(int(m.group(1)) - 5, 1, 1), _year_iv(int(m.group(1)))[1]))
    # full day dates
    run(_DAY_DMY, lambda m: (lambda d: (d, d) if d else None)(_day(m.group(1), m.group(2), m.group(3))))
    run(_DAY_MDY, lambda m: (lambda d: (d, d) if d else None)(_day(m.group(2), m.group(1), m.group(3))))
    # seasons: "winter 2023-24", "summer 2022"
    run(r"\bwinter\s+(\d{4})-\d{2}\b", lambda m: _season_iv("winter", int(m.group(1))))
    run(r"\b" + _SEASON + r"(?:\s+of)?,?\s+" + _YEAR + r"\b", lambda m: _season_iv(m.group(1).lower(), int(m.group(2))))
    # month + year: "July 2023", "July, 2023", "July of 2023"
    run(r"\b" + _MON + r",?\s+(?:of\s+)?" + _YEAR + r"\b", lambda m: _month_iv(int(m.group(2)), _mi(m.group(1))))
    # bare year
    run(r"(?<![\d$£€.,-])\b" + _YEAR + r"\b(?![\d,.]\d)", lambda m: _year_iv(int(m.group(1))))
    # bare month (memories only, needs ref): "in July", "since March", "mid-August" -> month in the ref year
    if ref is not None:
        run(r"\b(?:in|during|since|until|by|early|late|mid-?|of|this|last|next|end of|beginning of)\s+" + _MON
            + r"\b(?!\s+\d)",
            lambda m: _month_iv(ref.year, _mi(m.group(1))))
    return out


# ---------------------------------------------------------------------------
# Questions
# ---------------------------------------------------------------------------
_REL_HINT = re.compile(r"\b(last|recently|recent|just|earlier|ago|previous|past)\b", re.IGNORECASE)


def question_intervals(question: str) -> List[Interval]:
    """Absolute time window(s) a question asks about; [] if it mentions none."""
    if not question:
        return []
    q = question
    # "N weeks/days before D", "the week before D", "last weekend before D", "the Sunday before D"
    m = re.search(r"\bbefore\s+(?:the\s+)?(?=\d|" + _MON + ")", q, re.IGNORECASE)
    if m:
        hit = _parse_date_at(q[m.end():])
        if hit:
            d = hit[0]
            pre = q[:m.start()]
            n = re.search(_NUM_RE + r"\s+(days?|weeks?|months?)\s*$", pre, re.IGNORECASE)
            if n:
                k = int(n.group(1)) if n.group(1).isdigit() else _NUM.get(n.group(1).lower(), 1)
                days = {"d": 1, "w": 7, "m": 31}[n.group(2)[0].lower()] * k
                return [(d - timedelta(days=days + 7), d)]
            return [(d - timedelta(days=14), d)]
    # "by D" / "as of D" (cumulative): everything up to D
    m = re.search(r"\bby\s+(?=\d|" + _MON + ")", q, re.IGNORECASE)
    if m:
        hit = _parse_date_at(q[m.end():])
        if hit:
            return [(date(1900, 1, 1), hit[0])]
    ivs = _scan(q, ref=None)
    if not ivs:
        return []
    # day date plus a relative hint ("last Friday on 23 January", "recently ... on D"): the week up to D
    if _REL_HINT.search(q):
        ivs = [(a - timedelta(days=7), b) if a == b else (a, b) for a, b in ivs]
    return ivs


# ---------------------------------------------------------------------------
# Memories
# ---------------------------------------------------------------------------
def memory_intervals(content: str, session_time: Optional[str]) -> List[Interval]:
    ref = parse_session_date(session_time)
    ivs = _scan(content or "", ref)
    if ivs:
        return ivs
    return [(ref, ref)] if ref else []


def time_match(q_ivs: List[Interval], m_ivs: List[Interval]) -> bool:
    return any(a <= d and c <= b for a, b in q_ivs for c, d in m_ivs)
