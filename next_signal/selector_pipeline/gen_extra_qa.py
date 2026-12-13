#!/usr/bin/env python3
"""Extra training questions for the training conversations (test and val are not touched).

For every session of conv-43 / conv-47 the answer model (gpt-oss-120b) writes new
questions about that session, with priority on facts that CHANGE or ADVANCE an earlier
fact (the U labels give it the earlier message ids). Each question is then checked:
  - evidence ids exist and at least one is in this session
  - short answer, not a near-copy of an existing or another new question
  - the model answers it again from the evidence messages only (temperature 0)
    and that answer matches (token F1 >= 0.5)
Output: the renumbered dataset with the extra questions added (marked "extra": true)
and a report of what was kept and dropped.

  python gen_extra_qa.py --base-url http://127.0.0.1:PORT/v1 --out-dir DIR
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import string
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import OpenAI

DATA = Path("/nfs/roberts/scratch/cpsc4880/cpsc4880_hw627/memory2/data/locomo")
U_LABELS = Path("/nfs/roberts/scratch/cpsc4880/cpsc4880_hw627/memory2/test-outputs/merge_vu/u_labels.json")
TRAIN = ("conv-43", "conv-47")
DIA = re.compile(r"D(\d+):(\d+)")

GEN_PROMPT = """You write quiz questions that test long-term memory of a conversation between {a} and {b}.

Below are (1) a few EARLIER messages and (2) the full CURRENT session (session {s}, {date}).
{hints}
Write up to {k} NEW questions about the CURRENT session. In this order of priority:
  1. "update": the current session changes or continues something said earlier (a plan was done or
     cancelled, a number, place, job, opinion or status is different now). Ask about the NEW state,
     so that someone who only remembers the earlier message would answer wrongly.
  2. "temporal": when something in the current session happened. Give the answer as an absolute
     date or period computed from the session date (e.g. "the week before 8 May 2023"), never
     "yesterday" or "last week".
  3. "single": a specific personal fact stated in the current session (names, numbers, places,
     items, reasons).
Rules:
  - The answer must be stated in the messages, be short (at most 12 words) and unambiguous.
  - Do not ask about greetings, feelings in general, or advice.
  - Do not repeat or paraphrase any of these existing questions:
{existing}
  - "evidence": the ids of ALL messages needed for the answer, e.g. ["D3:5", "D{s}:7"].

Answer with JSON only:
{{"questions": [{{"type": "update", "question": "...", "answer": "...", "evidence": ["D{s}:1"]}}]}}

EARLIER MESSAGES
{earlier}

CURRENT SESSION
{current}
"""

CHECK_PROMPT = """Answer the question using only these messages. Give a short answer (at most 12 words).
If the messages do not answer it, reply exactly: unknown

{messages}

Question: {question}
Answer:"""


def norm_tokens(text: str) -> list[str]:
    text = str(text).lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the|and)\b", " ", text)
    return text.split()


def f1(pred: str, gold: str) -> float:
    p, g = norm_tokens(pred), norm_tokens(gold)
    common = sum((collections.Counter(p) & collections.Counter(g)).values())
    if not p or not g or not common:
        return 0.0
    prec, rec = common / len(p), common / len(g)
    return 2 * prec * rec / (prec + rec)


def jaccard(a: str, b: str) -> float:
    x, y = set(norm_tokens(a)), set(norm_tokens(b))
    return len(x & y) / len(x | y) if x | y else 0.0


def sessions_of(conv: dict) -> dict[int, list[dict]]:
    out = {}
    for key, value in conv.items():
        m = re.fullmatch(r"session_(\d+)", key)
        if m and isinstance(value, list):
            out[int(m[1])] = value
    return out


def line(turn: dict) -> str:
    return f"{turn['dia_id']} {turn['speaker']}: {turn['text']}"


def u_hints(conv_id: str) -> dict[int, list[dict]]:
    """session -> change/advance facts with their earlier message ids (any of the 3 label runs)."""
    if not U_LABELS.exists():
        return {}
    out = collections.defaultdict(list)
    for item in json.loads(U_LABELS.read_text())["sessions"]:
        if item["conversation_id"] != conv_id:
            continue
        seen = set()
        for run in item["labels"]:
            for fact in run:
                if fact["label"] in ("change", "advance") and fact["fact"] not in seen:
                    seen.add(fact["fact"])
                    out[int(item["session_id"])].append(fact)
    return out


def parse_json(text: str):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        return json.loads(m[0])
    except ValueError:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", default="gpt-oss-120b")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--per-session", type=int, default=8, help="questions asked for per session")
    ap.add_argument("--rounds", type=int, default=2, help="generation calls per session (different seeds)")
    ap.add_argument("--min-check-f1", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    client = OpenAI(base_url=args.base_url, api_key="EMPTY", timeout=900)

    def ask(prompt: str, seed: int, temperature: float) -> str:
        for attempt in range(3):
            try:
                r = client.chat.completions.create(
                    model=args.model, messages=[{"role": "user", "content": prompt}],
                    temperature=temperature, seed=seed + 1000 * attempt, max_tokens=6000,
                )
                return r.choices[0].message.content or ""
            except Exception as exc:  # one failed request must not stop the build
                print(f"request failed ({attempt + 1}/3): {exc}", flush=True)
        return ""

    data = json.loads((DATA / "locomo16_stage2_renumbered.json").read_text())
    report = {"kept": [], "dropped": collections.Counter(), "per_session": {}}

    for sample in data:
        conv_id = sample["sample_id"]
        if conv_id not in TRAIN:
            continue
        conv = sample["conversation"]
        by_session = sessions_of(conv)
        turns = {t["dia_id"]: (s, t) for s, ts in by_session.items() for t in ts}
        hints = u_hints(conv_id)
        existing = [q["question"] for q in sample["qa"]]

        jobs = []
        for s in sorted(by_session):
            h = hints.get(s, [])
            earlier_ids = sorted({e for f in h for e in f["earlier"] if e in turns and turns[e][0] < s},
                                 key=lambda d: tuple(map(int, DIA.fullmatch(d).groups())))
            earlier = "\n".join(
                f"[session {turns[e][0]}, {conv.get(f'session_{turns[e][0]}_date_time', '')}] {line(turns[e][1])}"
                for e in earlier_ids) or "(none)"
            hint_text = ""
            if h:
                hint_text = "Facts of the current session that change or continue earlier messages:\n" + "\n".join(
                    f"  - {f['fact']} (earlier: {', '.join(f['earlier'])})" for f in h) + "\n"
            own = [q["question"] for q in sample["qa"]
                   if any(int(m[1]) == s for m in (DIA.fullmatch(str(e)) for e in q.get("evidence", [])) if m)]
            prompt = GEN_PROMPT.format(
                a=conv["speaker_a"], b=conv["speaker_b"], s=s,
                date=conv.get(f"session_{s}_date_time", ""), hints=hint_text, k=args.per_session,
                existing="\n".join(f"    - {q}" for q in own) or "    (none)",
                earlier=earlier, current="\n".join(line(t) for t in by_session[s]),
            )
            jobs += [(s, prompt, seed) for seed in range(args.rounds)]

        with ThreadPoolExecutor(args.workers) as pool:
            answers = list(pool.map(lambda j: (j[0], ask(j[1], j[2], 0.7)), jobs))

        candidates = []
        for s, text in answers:
            parsed = parse_json(text)
            if not parsed or not isinstance(parsed.get("questions"), list):
                report["dropped"]["unparsable"] += 1
                continue
            for q in parsed["questions"]:
                if not isinstance(q, dict) or not q.get("question") or not q.get("answer"):
                    report["dropped"]["incomplete"] += 1
                    continue
                ev = [e for e in q.get("evidence") or [] if isinstance(e, str) and e in turns]
                if not ev or not any(turns[e][0] == s for e in ev) or any(turns[e][0] > s for e in ev):
                    report["dropped"]["bad_evidence"] += 1
                    continue
                if len(norm_tokens(q["answer"])) > 12:
                    report["dropped"]["long_answer"] += 1
                    continue
                candidates.append({"session": s, "type": str(q.get("type", "single")),
                                   "question": q["question"].strip(), "answer": str(q["answer"]).strip(),
                                   "evidence": ev})

        # near-duplicates: against the original questions, then among the new ones
        unique = []
        for c in candidates:
            if any(jaccard(c["question"], q) >= 0.6 for q in existing):
                report["dropped"]["copies_original"] += 1
            elif any(jaccard(c["question"], u["question"]) >= 0.6 for u in unique):
                report["dropped"]["duplicate_new"] += 1
            else:
                unique.append(c)

        def check(c):
            msgs = "\n".join(
                f"[session {turns[e][0]}, {conv.get(f'session_{turns[e][0]}_date_time', '')}] {line(turns[e][1])}"
                for e in c["evidence"])
            return ask(CHECK_PROMPT.format(messages=msgs, question=c["question"]), 0, 0.0).strip()

        with ThreadPoolExecutor(args.workers) as pool:
            rechecked = list(pool.map(check, unique))
        added = []
        for c, again in zip(unique, rechecked):
            score = f1(again, c["answer"])
            if score < args.min_check_f1:
                report["dropped"]["fails_recheck"] += 1
                continue
            sessions = {turns[e][0] for e in c["evidence"]}
            category = 2 if c["type"] == "temporal" else (1 if len(sessions) > 1 else 4)
            qa = {"question": c["question"], "answer": c["answer"], "evidence": c["evidence"],
                  "category": category, "extra": True, "extra_type": c["type"]}
            added.append(qa)
            report["kept"].append({**qa, "conversation_id": conv_id, "session": c["session"],
                                   "recheck_answer": again, "recheck_f1": round(score, 3)})
        sample["qa"] = sample["qa"] + added
        counts = collections.Counter(c["session"] for c in report["kept"] if c["conversation_id"] == conv_id)
        report["per_session"][conv_id] = {s: counts.get(s, 0) for s in sorted(by_session)}
        print(f"{conv_id}: {len(existing)} original + {len(added)} extra questions", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "locomo16_stage2_extra.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    report["dropped"] = dict(report["dropped"])
    (args.out_dir / "extra_qa_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    print("dropped:", report["dropped"])


if __name__ == "__main__":
    main()
