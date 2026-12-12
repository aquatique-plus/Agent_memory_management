"""Deterministic memory post-processing (opt-in), applied after each session together with consolidation.

REMA_DATE_NORM=1      rewrite relative time expressions in memory text using the session date, in the formats LoCoMo
                      gold answers use: "yesterday (8 June 2023)", "last week (the week before 9 June 2023)",
                      "last Friday (the Friday before 14 August 2023)", "next month (December 2023)", "last year (2022)".
                      A date the model already put in parentheses after the phrase is replaced (models often get it
                      wrong, e.g. "last week (31 October 2023)" = the session date itself).
REMA_CAPTION_INJECT=1 for every turn with a photo caption, make sure one memory states what the photo shows; if no memory
                      linked to that turn contains most of the caption words, insert "<speaker> shared a photo of <caption>".
"""
import os
import re
from datetime import datetime, timedelta

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
NUM = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
       "nine": 9, "ten": 10, "a couple of": 2, "couple of": 2, "a few": 3, "few": 3, "several": 3}
_SEASON = {"spring": 3, "summer": 6, "fall": 9, "autumn": 9, "winter": 12}


def date_enabled():
    return os.environ.get("REMA_DATE_NORM", "0").strip() == "1"


def caption_enabled():
    return os.environ.get("REMA_CAPTION_INJECT", "0").strip() == "1"


def parse_session_time(s):
    """'1:56 pm on 8 May, 2023' -> datetime(2023, 5, 8); None if unparseable."""
    if not s:
        return None
    m = re.search(r"(\d{1,2})\s+([A-Za-z]+),?\s+(\d{4})", str(s))
    if not m:
        return None
    try:
        return datetime.strptime(f"{m.group(1)} {m.group(2)[:3]} {m.group(3)}", "%d %b %Y")
    except ValueError:
        return None


def _d(dt):
    return f"{dt.day} {MONTHS[dt.month - 1]} {dt.year}"


def _m(y, mo):
    y += (mo - 1) // 12
    mo = (mo - 1) % 12 + 1
    return f"{MONTHS[mo - 1]} {y}"


def _resolve(phrase, sd):
    """Resolved form of one relative-time phrase (lowercase) for session date sd, or None."""
    p = phrase.lower().strip()
    if p.endswith("day before yesterday"):
        return _d(sd - timedelta(days=2))
    if p.endswith("day after tomorrow"):
        return _d(sd + timedelta(days=2))
    if p in ("yesterday", "last night"):
        return _d(sd - timedelta(days=1))
    if p in ("today", "tonight", "this morning", "this afternoon", "this evening"):
        return _d(sd)
    if p == "tomorrow":
        return _d(sd + timedelta(days=1))
    if p == "last week":
        return f"the week before {_d(sd)}"
    if p == "next week":
        return f"the week after {_d(sd)}"
    if p == "this week":
        return f"the week of {_d(sd)}"
    if p == "last weekend":
        return f"the weekend before {_d(sd)}"
    if p in ("this weekend", "next weekend"):
        return f"the weekend after {_d(sd)}"
    if p == "last month":
        return _m(sd.year, sd.month - 1)
    if p == "next month":
        return _m(sd.year, sd.month + 1)
    if p == "this month":
        return _m(sd.year, sd.month)
    if p == "last year":
        return str(sd.year - 1)
    if p == "next year":
        return str(sd.year + 1)
    if p == "this year":
        return str(sd.year)
    m = re.fullmatch(r"(last|next|this) (monday|tuesday|wednesday|thursday|friday|saturday|sunday)", p)
    if m:
        wd = m.group(2).capitalize()
        return f"the {wd} before {_d(sd)}" if m.group(1) == "last" else f"the {wd} after {_d(sd)}"
    m = re.fullmatch(r"(last|this|next) (spring|summer|fall|autumn|winter)", p)
    if m:
        y = sd.year
        if m.group(1) == "last" and sd.month <= _SEASON[m.group(2)] + 2:  # season not over yet -> previous year
            y -= 1
        if m.group(1) == "next" and _SEASON[m.group(2)] <= sd.month:
            y += 1
        return f"{m.group(2)} {y}"
    m = re.fullmatch(r"(a couple of|couple of|a few|few|several|an?|one|two|three|four|five|six|seven|eight|nine|ten|\d+) "
                     r"(day|days|week|weeks|month|months|year|years) ago", p)
    if m:
        n = int(m.group(1)) if m.group(1).isdigit() else NUM.get(m.group(1))
        unit = m.group(2).rstrip("s")
        vague = m.group(1) in ("a few", "few", "several", "a couple of", "couple of")
        if unit == "day":
            return f"a few days before {_d(sd)}" if vague else _d(sd - timedelta(days=n))
        if unit == "week":
            return f"{m.group(1)} weeks before {_d(sd)}"
        if unit == "month":
            return f"{m.group(1)} months before {_d(sd)}" if vague else _m(sd.year, sd.month - n)
        if unit == "year":
            return f"{m.group(1)} years before {sd.year}" if vague else str(sd.year - n)
    return None


_PHRASE = re.compile(
    r"\b((?:the )?day before yesterday|(?:the )?day after tomorrow|yesterday|last night|today|tonight|this (?:morning|afternoon|evening)|tomorrow|"
    r"(?:last|next|this) (?:week|weekend|month|year|monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
    r"spring|summer|fall|autumn|winter)|"
    r"(?:a couple of|couple of|a few|few|several|an?|one|two|three|four|five|six|seven|eight|nine|ten|\d+) "
    r"(?:days?|weeks?|months?|years?) ago)\b"
    r"(\s*\([^)]*\))?", re.I)


def normalize_dates(text, session_time):
    """Return text with every relative time phrase followed by its resolved date (existing parentheses replaced)."""
    sd = parse_session_time(session_time) if not isinstance(session_time, datetime) else session_time
    if sd is None or not text:
        return text

    def sub(m):
        res = _resolve(m.group(1), sd)
        return f"{m.group(1)} ({res})" if res else m.group(0)
    return _PHRASE.sub(sub, text)


def entry_session_time(mem):
    """Session time of the turn an entry was first written from."""
    hist = mem.get("mention_history") or []
    if hist and hist[0].get("session_time"):
        return hist[0]["session_time"]
    return mem.get("first_session_time") or mem.get("session_time")


def normalize_memory_dates(memory, session_id=None):
    """Rewrite entries written in `session_id` (all if None) in place via Memory.update, so embeddings stay in sync.
    Returns the number of entries changed."""
    changed = 0
    for m in list(memory.memories):
        sid = m.get("last_session_id") or m.get("session_id")
        if session_id is not None and sid != session_id:
            continue
        new = normalize_dates(m.get("content", ""), entry_session_time(m))
        if new != m.get("content"):
            dia = (m.get("dia_ids") or [""])[-1]
            try:
                memory.update(m["memory_id"], new, dia)
            except Exception:
                m["content"] = new
            changed += 1
    return changed


def _ctoks(s):
    stop = {"a", "an", "the", "of", "with", "on", "in", "and", "photo", "picture", "image", "is", "are", "to", "at"}
    return {w for w in re.sub(r"[^a-z0-9 ]", " ", str(s).lower()).split() if w not in stop and len(w) > 2}


def inject_captions(memory, turns, sample_id=None):
    """turns: list of dicts with speaker, dia_id, session_id, session_time, blip_caption. Inserts missing photo facts.
    Returns the number inserted."""
    linked = {}
    for m in memory.memories:
        for d in m.get("dia_ids", []):
            linked.setdefault(d, []).append(m.get("content", ""))
    n = 0
    for t in turns:
        cap = t.get("blip_caption")
        if not cap:
            continue
        ct = _ctoks(cap)
        if not ct:
            continue
        have = _ctoks(" ".join(linked.get(t.get("dia_id"), [])))
        if len(ct & have) / len(ct) >= 0.5:
            continue
        cap_clean = re.sub(r"^(a )?(photo|photography|picture|image) of ", "", cap.strip(), flags=re.I)
        content = f"{t.get('speaker')} shared a photo of {cap_clean}"
        memory.insert(sample_id or t.get("sample_id", ""), t.get("session_id"), t.get("session_time"),
                      t.get("speaker"), content, t.get("dia_id"))
        n += 1
    return n
