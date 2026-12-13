"""The two reasons to reroll a session.

V  reproducible variance: do the k rerolls differ in a way that does not depend on
   which questions are asked? Covariance of the branch scores between DIFFERENT
   questions, averaged over all question pairs. This is the average over all ways of
   splitting the questions into two parts: luck on single questions cancels out, so V
   is about 0 (it may be negative) when the branches are equally good.
U  share of the session's facts that change or advance an earlier fact, labelled by
   the answer agent's model from the dialogue, with the session-position trend removed.

No torch / verl imports.
"""

from __future__ import annotations

import json
import math
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

Key = Tuple[str, int]
LABELS = ("new", "repeat", "change", "advance")


# ---- V ---------------------------------------------------------------------
def _centred(rows: Sequence[Sequence[float]]) -> List[List[float]]:
    out = []
    for row in rows:
        mean = sum(row) / len(row)
        out.append([x - mean for x in row])
    return out


def _cov(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b)) / (len(a) - 1)


def pair_covariance(rows: Sequence[Sequence[float]]) -> Optional[float]:
    """Mean covariance over all pairs of different questions (questions x branches)."""
    q = len(rows)
    if q < 2:
        return None
    c = _centred(rows)
    total = [sum(col) for col in zip(*c)]
    return (_cov(total, total) - sum(_cov(r, r) for r in c)) / (q * (q - 1))


def reproducible_variance(
    own: Sequence[Sequence[float]],
    other: Sequence[Sequence[float]],
    session_weight: float,
    min_questions: int = 6,
) -> Optional[float]:
    """V of the training reward w*own + (1-w)*other; None with too few session questions."""
    if len(own) < max(2, min_questions):
        return None
    v_own = pair_covariance(own)
    if not other:
        return v_own
    w = session_weight
    mean_own = [sum(col) / len(own) for col in zip(*_centred(own))]
    mean_other = [sum(col) / len(other) for col in zip(*_centred(other))]
    v = w * w * v_own + 2 * w * (1 - w) * _cov(mean_own, mean_other)
    v_other = pair_covariance(other)
    return v + (1 - w) ** 2 * (v_other if v_other is not None else 0.0)


def record_v(record: Mapping, session_weight: float, min_questions: int = 6) -> Optional[float]:
    own, other = [], []
    for qa_id, row in record["question_scores"].items():
        (own if record["question_is_session"][qa_id] else other).append(row)
    return reproducible_variance(own, other, session_weight, min_questions)


# ---- scores ----------------------------------------------------------------
def z_scores(values: Mapping, clip: float = 2.0) -> Dict:
    """z-scores of the given values; all 0 when there is nothing to compare."""
    if len(values) < 2:
        return {k: 0.0 for k in values}
    # fsum: the result must not depend on the order of the dict (resume)
    mean = math.fsum(values.values()) / len(values)
    sd = (math.fsum((v - mean) ** 2 for v in values.values()) / len(values)) ** 0.5
    if sd < 1e-12:
        return {k: 0.0 for k in values}
    return {k: max(-clip, min(clip, (v - mean) / sd)) for k, v in values.items()}


def remove_position(u: Mapping[Key, float]) -> Dict[Key, float]:
    """Residual of U on the session number (one line over all conversations).

    The first session of a conversation has no earlier fact to update: it takes no part
    in the fit and gets the lowest residual of all.
    """
    first = {c: min(s for cc, s in u if cc == c) for c, _ in u}
    points = [(s, v) for (c, s), v in u.items() if s != first[c]]
    if len(points) < 2:
        return {k: 0.0 for k in u}
    mx = sum(x for x, _ in points) / len(points)
    my = sum(y for _, y in points) / len(points)
    sxx = sum((x - mx) ** 2 for x, _ in points)
    slope = sum((x - mx) * (y - my) for x, y in points) / sxx if sxx else 0.0
    out = {(c, s): v - my - slope * (s - mx) for (c, s), v in u.items() if s != first[c]}
    low = min(out.values())
    out.update({(c, s): low for (c, s) in u if s == first[c]})
    return out


# ---- U labels --------------------------------------------------------------
PROMPT = """Below are the earlier sessions and the newest session of a conversation between two people.

List the personal facts stated in the NEWEST session (events, plans, states, preferences, relationships, possessions). Skip greetings, encouragement and small talk. Compare every fact with the earlier sessions and give it exactly one label:
- "new": the earlier sessions say nothing about this matter
- "repeat": the earlier sessions already say it; nothing changed
- "change": it replaces or contradicts an earlier fact (a plan was cancelled, a job, place, opinion or number is different now)
- "advance": it is the next step of the same earlier matter (a plan was carried out, a project was finished, a problem was solved, a new stage began)
A different event of a similar kind is "new", not "change" or "advance".
For "repeat", "change" and "advance" give the id of the earlier message in "earlier", for example "D3:7".

Answer with JSON only:
{"facts": [{"fact": "...", "label": "new", "earlier": null}]}

EARLIER SESSIONS
%s

NEWEST SESSION
%s
"""


def _dialogue(turns: Sequence[Mapping]) -> str:
    lines, last = [], None
    for t in turns:
        if t.get("session_time") != last:
            last = t.get("session_time")
            lines.append(f"[{last}]")
        lines.append(f"{t.get('dia_id')} {t.get('speaker')}: {t.get('text')}")
    return "\n".join(lines)


def u_prompt(earlier: Sequence[Sequence[Mapping]], current: Sequence[Mapping]) -> str:
    return PROMPT % ("\n\n".join(_dialogue(t) for t in earlier), _dialogue(current))


def parse_labels(text: str, earlier_ids: set) -> Optional[List[dict]]:
    """Facts with checked labels, or None when the answer is unusable.

    "change" / "advance" without a real earlier message id does not count as one.
    """
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        facts = json.loads(m[0])["facts"]
    except (ValueError, KeyError, TypeError):
        return None
    if not isinstance(facts, list):
        return None
    out = []
    for f in facts:
        if not isinstance(f, dict) or f.get("label") not in LABELS:
            continue
        ref = f.get("earlier")
        refs = ref if isinstance(ref, list) else re.findall(r"D\d+:\d+", str(ref or ""))
        label = f["label"]
        if label in ("change", "advance") and not any(r in earlier_ids for r in refs):
            label = "unsupported"
        out.append({"fact": str(f.get("fact", "")), "label": label, "earlier": refs})
    return out or None


def update_share(facts: Sequence[Mapping]) -> float:
    return sum(f["label"] in ("change", "advance") for f in facts) / len(facts)


def label_sessions(
    sessions: Mapping[str, Mapping[int, Sequence[Mapping]]],
    ask: Callable[[str, int], str],
    repeats: int = 3,
    workers: int = 8,
    retries: int = 2,
) -> Dict[Key, dict]:
    """sessions: conversation -> session id -> turns. ask(prompt, seed) -> answer text.

    Every session is labelled `repeats` times; U is the mean share.
    """
    jobs = []
    for conv, by_session in sessions.items():
        order = sorted(by_session)
        for i, sid in enumerate(order):
            if i == 0:
                continue
            earlier = [by_session[s] for s in order[:i]]
            ids = {t.get("dia_id") for turns in earlier for t in turns}
            prompt = u_prompt(earlier, by_session[sid])
            jobs += [((str(conv), int(sid)), prompt, ids, r) for r in range(repeats)]

    def run(job):
        key, prompt, ids, r = job
        for attempt in range(retries + 1):
            try:
                facts = parse_labels(ask(prompt, 1000 * attempt + r), ids)
            except Exception as exc:
                print(f"[U] {key} request failed: {exc}", flush=True)
                facts = None
            if facts:
                return key, facts
        return key, None

    out: Dict[Key, dict] = {}
    for conv, by_session in sessions.items():
        if by_session:
            out[(str(conv), int(min(by_session)))] = {"u": 0.0, "shares": [], "labels": []}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for key, facts in pool.map(run, jobs):
            item = out.setdefault(key, {"u": None, "shares": [], "labels": []})
            if facts:
                item["shares"].append(update_share(facts))
                item["labels"].append(facts)
    for item in out.values():
        if item["shares"]:
            item["u"] = sum(item["shares"]) / len(item["shares"])
    return out
