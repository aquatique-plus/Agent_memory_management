"""Rule-based relative -> absolute time normalisation for memory contents (no LLM).

A fact like "Maria joined a gym last week" stored with session_time "2:31 pm on 16 June, 2023" becomes
"Maria joined a gym last week (the week before 16 June 2023)". The relative phrase is kept and the absolute
time is appended in parentheses right after it, in LoCoMo's gold-answer style ("7 May 2023", "the week before
9 June 2023", "June 2023", "2022").

Only unambiguous patterns are converted; vague ones ("recently", "a while ago", bare "on Friday") are left as is.
Already-normalised phrases (followed by "(") are skipped, so applying it twice is a no-op.

Usage: normalize_relative_time(content, session_time) -> (new_content, n_converted)
"""
from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Optional, Tuple

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]
_MONTH_IDX = {m.lower(): i + 1 for i, m in enumerate(MONTHS)}
_MONTH_IDX.update({m[:3].lower(): i + 1 for i, m in enumerate(MONTHS)})
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
_NUM = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
        "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "a couple of": 2, "a couple": 2, "couple of": 2}
_NUM_RE = r"(\d{1,2}|an?|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|(?:a )?couple(?: of)?)"
SEASONS = {"spring": (3, 5), "summer": (6, 8), "fall": (9, 11), "autumn": (9, 11)}


def parse_session_date(session_time: Optional[str]) -> Optional[date]:
    """'1:56 pm on 8 May, 2023' -> date(2023, 5, 8). Also accepts '8 May 2023' / 'May 8, 2023'."""
    if not session_time or not isinstance(session_time, str):
        return None
    s = session_time.lower()
    m = re.search(r"(\d{1,2})\s+([a-z]+),?\s+(\d{4})", s)
    if m and m.group(2) in _MONTH_IDX:
        d, mon, y = int(m.group(1)), _MONTH_IDX[m.group(2)], int(m.group(3))
    else:
        m = re.search(r"([a-z]+)\s+(\d{1,2}),?\s+(\d{4})", s)
        if not (m and m.group(1) in _MONTH_IDX):
            return None
        d, mon, y = int(m.group(2)), _MONTH_IDX[m.group(1)], int(m.group(3))
    try:
        return date(y, mon, d)
    except ValueError:
        return None


def fmt_day(d: date) -> str:
    return f"{d.day} {MONTHS[d.month - 1]} {d.year}"


def fmt_month(y: int, m: int) -> str:
    return f"{MONTHS[m - 1]} {y}"


def _add_months(y: int, m: int, k: int) -> Tuple[int, int]:
    t = y * 12 + (m - 1) + k
    return t // 12, t % 12 + 1


def _num(tok: str) -> int:
    tok = tok.lower().strip()
    return int(tok) if tok.isdigit() else _NUM[tok]


def _last_weekday(D: date, wd: int) -> date:
    """Most recent `wd` strictly before D."""
    delta = (D.weekday() - wd) % 7 or 7
    return D - timedelta(days=delta)


def _next_weekday(D: date, wd: int) -> date:
    """First `wd` strictly after D."""
    delta = (wd - D.weekday()) % 7 or 7
    return D + timedelta(days=delta)


def _weekend(sat: date) -> str:
    sun = sat + timedelta(days=1)
    if sat.month == sun.month:
        return f"the weekend of {sat.day}-{sun.day} {MONTHS[sat.month - 1]} {sat.year}"
    return f"the weekend of {fmt_day(sat)}-{fmt_day(sun)}"


def _season_label(season: str, y: int) -> str:
    return f"{season} {y}"


def _last_season(D: date, season: str) -> str:
    """Most recent season that has ended before D ('last summer' in Oct 2023 -> summer 2023)."""
    if season == "winter":  # Dec-Feb, labelled by the year of its December
        y = D.year - 1 if D.month >= 3 else D.year - 2
        if D.month == 12:
            y = D.year - 1
        return f"winter {y}-{str(y + 1)[2:]}"
    start, end = SEASONS[season]
    y = D.year if D.month > end else D.year - 1
    return _season_label(season, y)


def _next_season(D: date, season: str) -> str:
    """First season that starts after D ('next summer' in Oct 2023 -> summer 2024)."""
    if season == "winter":
        y = D.year if D.month < 12 else D.year + 1
        if D.month <= 2:
            y = D.year
        return f"winter {y}-{str(y + 1)[2:]}"
    start, end = SEASONS[season]
    y = D.year if D.month < start else D.year + 1
    return _season_label(season, y)


def _this_season(D: date, season: str) -> str:
    if season == "winter":
        y = D.year if D.month == 12 else D.year - 1 if D.month <= 2 else D.year
        return f"winter {y}-{str(y + 1)[2:]}"
    return _season_label(season, D.year)


_WD = "(" + "|".join(WEEKDAYS) + ")"
_SEASON = r"(spring|summer|fall|autumn|winter)"
_PART = r"(?:\s+(?:morning|afternoon|evening|night))?"

# (pattern, handler(match, D) -> absolute string or None). Longer / more specific patterns first.
_RULES = [
    (r"\bthe day before yesterday\b", lambda m, D: fmt_day(D - timedelta(days=2))),
    (r"\bthe day after tomorrow\b", lambda m, D: fmt_day(D + timedelta(days=2))),
    (r"\byesterday" + _PART + r"\b", lambda m, D: fmt_day(D - timedelta(days=1))),
    (r"\blast night\b", lambda m, D: fmt_day(D - timedelta(days=1))),
    (r"\btomorrow" + _PART + r"\b", lambda m, D: fmt_day(D + timedelta(days=1))),
    (r"\b(?:today|tonight|this (?:morning|afternoon|evening))\b", lambda m, D: fmt_day(D)),
    # N units ago / in N units
    (r"\b" + _NUM_RE + r"\s+days?\s+ago\b", lambda m, D: fmt_day(D - timedelta(days=_num(m.group(1))))),
    (r"\b" + _NUM_RE + r"\s+weeks?\s+ago\b",
     lambda m, D: "the week of " + fmt_day(D - timedelta(weeks=_num(m.group(1))))),
    (r"\b" + _NUM_RE + r"\s+months?\s+ago\b",
     lambda m, D: fmt_month(*_add_months(D.year, D.month, -_num(m.group(1))))),
    (r"\b" + _NUM_RE + r"\s+years?\s+ago\b", lambda m, D: str(D.year - _num(m.group(1)))),
    (r"\ba few days ago\b", lambda m, D: "a few days before " + fmt_day(D)),
    (r"\ba few weeks ago\b", lambda m, D: "a few weeks before " + fmt_day(D)),
    (r"\ba few months ago\b", lambda m, D: "a few months before " + fmt_day(D)),
    (r"\ba few years ago\b", lambda m, D: "a few years before " + str(D.year)),
    (r"\bin\s+" + _NUM_RE + r"\s+days?\b", lambda m, D: fmt_day(D + timedelta(days=_num(m.group(1))))),
    (r"\bin\s+" + _NUM_RE + r"\s+weeks?\b",
     lambda m, D: "the week of " + fmt_day(D + timedelta(weeks=_num(m.group(1))))),
    (r"\bin\s+" + _NUM_RE + r"\s+months?\b",
     lambda m, D: fmt_month(*_add_months(D.year, D.month, _num(m.group(1))))),
    # weekdays
    (r"\b(?:last|this past|past)\s+" + _WD + _PART + r"\b",
     lambda m, D: fmt_day(_last_weekday(D, WEEKDAYS.index(m.group(1).lower())))),
    (r"\b(?:next|this coming|coming)\s+" + _WD + _PART + r"\b",
     lambda m, D: fmt_day(_next_weekday(D, WEEKDAYS.index(m.group(1).lower())))),
    # weekends
    (r"\b(?:last|this past|past)\s+weekend\b",
     lambda m, D: _weekend(_last_weekday(D - timedelta(days=1), 5)) if D.weekday() == 6
     else _weekend(_last_weekday(D, 5))),
    (r"\b(?:next|this coming|coming)\s+weekend\b",
     lambda m, D: _weekend(D - timedelta(days=D.weekday() - 5)) if D.weekday() >= 5
     else _weekend(_next_weekday(D, 5))),
    # weeks
    (r"\b(?:last|past|this past|the past|previous)\s+week\b", lambda m, D: "the week before " + fmt_day(D)),
    (r"\bnext week\b", lambda m, D: "the week after " + fmt_day(D)),
    (r"\b(?:earlier\s+)?this week\b", lambda m, D: "the week of " + fmt_day(D)),
    # months
    (r"\b(?:last|past|this past|the past|previous)\s+month\b",
     lambda m, D: fmt_month(*_add_months(D.year, D.month, -1))),
    (r"\bnext month\b", lambda m, D: fmt_month(*_add_months(D.year, D.month, 1))),
    (r"\b(?:earlier\s+|later\s+)?this month\b", lambda m, D: fmt_month(D.year, D.month)),
    # seasons
    (r"\b(?:last|this past|past)\s+" + _SEASON + r"\b", lambda m, D: _last_season(D, m.group(1).lower())),
    (r"\bnext\s+" + _SEASON + r"\b", lambda m, D: _next_season(D, m.group(1).lower())),
    (r"\bthis\s+" + _SEASON + r"\b", lambda m, D: _this_season(D, m.group(1).lower())),
    # years
    (r"\b(?:last|past|this past|the past|previous)\s+year\b", lambda m, D: str(D.year - 1)),
    (r"\bnext year\b", lambda m, D: str(D.year + 1)),
    (r"\b(?:earlier\s+|later\s+)?this year\b", lambda m, D: str(D.year)),
]
_COMPILED = [(re.compile(p, re.IGNORECASE), h) for p, h in _RULES]
_ALREADY = re.compile(r"^\s*\(")

# ---- tense-resolved phrases: "on Friday", "this Friday", "Friday night", "on the weekend", "this weekend" ----
# The direction comes from the tense marker nearest to the phrase inside the same sentence (split at . ! ? ;):
# past -> the closest such day before the session date, future -> the closest one after it; no marker -> left as is.
_FUTURE = re.compile(
    r"\b(?:will|won't|shall|'ll|going to|gonna|plans? to|planning(?: to)?|hopes? to|hoping to|wants? to|wanting to|"
    r"intends? to|about to|aims? to|would like to|can't wait|cannot wait|looking forward|upcoming|scheduled|"
    r"excited to|ready to|(?:is|are|am)\s+(?:\w+ing))\b", re.IGNORECASE)
_PAST_IRREGULAR = (
    "was were had did went got saw made took met came found gave bought won told said left felt ran began became "
    "brought caught chose drew drove ate fell flew forgot grew heard held hurt kept knew led lost meant paid put read "
    "rode rang rose sang sat slept spoke spent stood swam taught thought threw understood woke wore wrote sent built "
    "broke shared got").split()
_ADJ_ED = set(("excited interested inspired thrilled scared tired motivated determined worried amazed pleased "
               "surprised stressed overwhelmed bored relaxed dedicated committed focused involved related based "
               "called named need needed indeed seed red bed hundred speed proud shed feed weed bleed "
               "talented blessed skilled devoted obsessed passionate").split())
_PAST_ED = re.compile(r"\b(\w+ed)\b", re.IGNORECASE)
_PAST_IRR = re.compile(r"\b(?:" + "|".join(_PAST_IRREGULAR) + r"|has been|have been|had been|used to)\b", re.IGNORECASE)
_NOT_PAST_BEFORE = re.compile(r"(?:\b(?:is|are|am|be|being|been|feel|feels|feeling|seems|looks|get|gets|getting|so|"
                              r"very|really|more|most|super|too)\s+)$", re.IGNORECASE)


def _tense(content: str, s: int, e: int) -> Optional[str]:
    """'past' / 'future' from the tense marker nearest to content[s:e] in its sentence, else None."""
    left = max(content.rfind(c, 0, s) for c in ".!?;") + 1
    rights = [i for i in (content.find(c, e) for c in ".!?;") if i >= 0]
    right = min(rights) if rights else len(content)
    seg_start = left
    seg = content[left:right]
    marks = []  # (distance, kind)

    def dist(ms, me):
        a, b = ms + seg_start, me + seg_start
        return 0 if (a < e and b > s) else (s - b if b <= s else a - e)
    for m in _FUTURE.finditer(seg):
        marks.append((dist(*m.span()), "future"))
    for m in _PAST_IRR.finditer(seg):
        marks.append((dist(*m.span()), "past"))
    for m in _PAST_ED.finditer(seg):
        w = m.group(1).lower()
        if w in _ADJ_ED or _NOT_PAST_BEFORE.search(seg[:m.start()]):
            continue
        marks.append((dist(*m.span()), "past"))
    if not marks:
        return None
    marks.sort(key=lambda x: x[0])
    return marks[0][1]


def _weekday_by_tense(m, D, tense):
    wd = WEEKDAYS.index(m.group(1).lower())
    return fmt_day(_last_weekday(D, wd) if tense == "past" else _next_weekday(D, wd))


def _weekend_by_tense(m, D, tense):
    # past: the latest Saturday before D (on a Sunday that is yesterday); future: D itself on a Saturday, else the
    # next Saturday.
    if tense == "past":
        return _weekend(_last_weekday(D, 5))
    return _weekend(D if D.weekday() == 5 else _next_weekday(D, 5))


_TENSE_RULES = [(re.compile(p, re.IGNORECASE), h) for p, h in [
    (r"\b(?:on|this)\s+" + _WD + _PART + r"\b(?!s)", _weekday_by_tense),
    (r"\b" + _WD + r"\s+(?:morning|afternoon|evening|night)\b", _weekday_by_tense),
    (r"\b(?:on|over|during)\s+the\s+weekend\b", _weekend_by_tense),
    (r"\bthis\s+weekend\b", _weekend_by_tense),
]]


def normalize_relative_time(content: str, session_time: Optional[str]) -> Tuple[str, int]:
    """Append the absolute time after every relative time phrase in `content`. Returns (content, n_converted)."""
    if not content or not isinstance(content, str):
        return content, 0
    D = parse_session_date(session_time)
    if D is None:
        return content, 0
    spans = []  # (start, end, absolute) of non-overlapping matches, earlier rules win
    rules = [(rx, h, False) for rx, h in _COMPILED] + [(rx, h, True) for rx, h in _TENSE_RULES]
    for rx, handler, by_tense in rules:
        for m in rx.finditer(content):
            s, e = m.span()
            if any(s < e2 and e > s2 for s2, e2, _ in spans):
                continue
            if _ALREADY.match(content[e:]):
                continue
            try:
                if by_tense:
                    tense = _tense(content, s, e)
                    absolute = handler(m, D, tense) if tense else None
                else:
                    absolute = handler(m, D)
            except (KeyError, ValueError, OverflowError):
                absolute = None
            if absolute:
                spans.append((s, e, absolute))
    if not spans:
        return content, 0
    out, last = [], 0
    for s, e, absolute in sorted(spans):
        out.append(content[last:e])
        out.append(f" ({absolute})")
        last = e
    out.append(content[last:])
    return "".join(out), len(spans)


# ---------------------------------------------------------------------------
# QA-time (retrieval-time) normalisation, env REMA_QA_TIME_NORMALIZE=1 (rema.py):
# the loaded memory bank gets normalize_relative_time() on every item (with its own session_time), and the
# question's absolute dates are rewritten to the same "D Month YYYY" form the annotations use, before retrieval.
# ---------------------------------------------------------------------------
_MON_RE = r"(January|February|March|April|May|June|July|August|September|October|November|December)"
_Q_MDY = re.compile(_MON_RE + r"\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})\b", re.IGNORECASE)   # December 4, 2023
_Q_DMY = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+" + _MON_RE + r",\s*(\d{4})\b", re.IGNORECASE)  # 16 June, 2023


def normalize_question_time(question: str) -> str:
    """'What was Sam doing on December 4, 2023?' -> '... on 4 December 2023?'; '16 June, 2023' -> '16 June 2023'."""
    if not question or not isinstance(question, str):
        return question
    cap = lambda s: s[:1].upper() + s[1:].lower()
    q = _Q_MDY.sub(lambda m: f"{int(m.group(2))} {cap(m.group(1))} {m.group(3)}", question)
    q = _Q_DMY.sub(lambda m: f"{int(m.group(1))} {cap(m.group(2))} {m.group(3)}", q)
    return q


def normalize_memory_bank(memory) -> int:
    """In place: normalize_relative_time on every item of a loaded Memory, then re-embed. Returns #items changed."""
    changed = 0
    for item in memory.memories:
        st = item.get("session_time") or item.get("last_session_time")
        new, k = normalize_relative_time(item.get("content", ""), st)
        if k:
            item["content"] = new
            changed += 1
    if changed:
        memory._rebuild_embeddings()
    return changed
