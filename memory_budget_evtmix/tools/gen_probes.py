#!/usr/bin/env python3
"""Frame-3 synthetic probes: label-free (question, short answer, dia_id) triples written from the raw LoCoMo
turns of the given conversations, for the reconstruction (fidelity) reward. No gold QA or evidence is used.

Only extractive probes are kept: the answer's content tokens must appear in the cited turn (text + image
caption), and the dia_id must belong to the session. Output: {conv_id: {session_id: [probe, ...]}}.

  python gen_probes.py --model <Qwen2.5-7B-Instruct dir> --convs conv-43,conv-47 --out probes.json
"""
import argparse, json, re
from pathlib import Path

LOCOMO = Path(__file__).resolve().parents[2] / "Agent_memory_management-main/Agent_memory_management-8sess/src/data/locomo/locomo10.json"
STOP = set("a an the of to in on at for and or is was were be been with by from as it its that this "
           "he she they her his their them him i you we my our your".split())

PROMPT = """Below is one session of a conversation between two people{date}. Write quiz questions that a careful reader could answer later ONLY by remembering a specific detail from this session: what exactly, when, where, why, with whom, names, what a shared photo showed ([Sent an image showing ...]), opinions with their content.

Rules:
- One question per informative turn at most; skip greetings and small talk. Aim for about {k} questions.
- The answer must be a short span (1-6 words) copied from that turn's text or image description.
- Each question names the person (no "he"/"she") and must be answerable from that single turn.
- Give the dia_id of the turn that contains the answer.

Session:
{turns}

Return only JSON: {{"probes": [{{"question": "...", "answer": "...", "dia_id": "D1:3"}}]}}"""

DATE_PROMPT = """Below is one session of a conversation between two people. The session took place on {date}. Write questions of the form "When did <person> <event>?" for events in this session that come with a time reference ("yesterday", "last week", "two years ago", "next month", "in 2019", "on Friday").

Rules:
- Resolve the time reference against the session date and give the answer as an absolute date or period:
  "yesterday" in a 8 May 2023 session -> "7 May 2023"; "last week" -> "the week before 8 May 2023";
  "last year" -> "2022"; "next month" -> "June 2023"; "in 2019" -> "2019".
- The answer MUST contain a year. Skip events without a time reference.
- Each question names the person (no "he"/"she") and the specific event.
- Give the dia_id of the turn that contains the time reference.

Session:
{turns}

Return only JSON: {{"probes": [{{"question": "...", "answer": "...", "dia_id": "D1:3"}}]}}"""
REL_PROMPT = """Below is one session of a conversation between two people{date}. Write quiz questions that test whether a reader remembered how two pieces of information in this session are CONNECTED. Good kinds:
- why: "Why did Caroline choose that adoption agency?" (the reason given)
- at the same time: "What was Nate doing while Joanna was on her road trip?"
- with whom / for whom / whose: "Whose birthday did Melanie celebrate?"
- favorite or choice: "What does Evan love painting the most?" (when the turn and its photo together say it)
- reply to an earlier turn: "What did Sam agree to try instead of soda?" (the answer is in the suggestion Sam replies to)
- photo in context: "What did the photo Jolene shared about feeling overwhelmed show?"

Rules:
- The answer must be a short span (1-8 words) copied from the session text or an image description.
- Each question names the person (no "he"/"she") and mentions the event it is about.
- Give the dia_id of the turn of the person the question is about (the turn whose memory should hold the answer);
  the answer may come from a turn up to 3 turns before or after it.
- Aim for about {k} questions; skip the session if nothing is connected.

Session:
{turns}

Return only JSON: {{"probes": [{{"question": "...", "answer": "...", "dia_id": "D1:3"}}]}}"""
TIME_WORDS = re.compile(r"\b(yesterday|today|tomorrow|tonight|last|next|ago|weekend|monday|tuesday|wednesday|thursday|friday|saturday|sunday|january|february|march|april|may|june|july|august|september|october|november|december|(19|20)\d\d)\b", re.I)


def toks(s):
    return {w for w in re.findall(r"[a-z0-9]+", str(s).lower()) if w not in STOP}


def sessions(conv):
    c = conv["conversation"]
    for k, v in c.items():
        m = re.fullmatch(r"session_(\d+)", k)
        if m and isinstance(v, list) and v:
            yield int(m.group(1)), c.get(f"{k}_date_time", ""), v


def turn_text(t):
    txt = t.get("text", "")
    if t.get("blip_caption"):
        txt += f" [Sent an image showing {t['blip_caption']}]"
    return txt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--convs", default="conv-43,conv-47")
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=3, help="generations per session, probes merged + deduped")
    ap.add_argument("--mode", choices=["detail", "date", "relation"], default="detail",
                    help="detail: extractive span probes; date: 'When did X ...?' with the date resolved from the session date")
    ap.add_argument("--merge_with", help="probes JSON to merge into the output (e.g. the detail probes)")
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    want = set(a.convs.split(","))
    data = [c for c in json.load(open(LOCOMO)) if c["sample_id"] in want]
    tok = AutoTokenizer.from_pretrained(a.model)
    jobs, prompts = [], []
    for conv in data:
        for sid, date, turns in sessions(conv):
            lines = "\n".join(json.dumps({"speaker": t["speaker"], "text": turn_text(t), "dia_id": t["dia_id"]}, ensure_ascii=False) for t in turns)
            if a.mode == "date":
                if not date:
                    continue
                p = DATE_PROMPT.format(date=date, turns=lines)
            elif a.mode == "relation":
                p = REL_PROMPT.format(date=f" on {date}" if date else "", k=max(2, len(turns) // 5), turns=lines)
            else:
                p = PROMPT.format(date=f" on {date}" if date else "", k=max(3, len(turns) // 3), turns=lines)
            prompts.append(tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True))
            jobs.append((conv["sample_id"], sid, {t["dia_id"]: turn_text(t) for t in turns}))
    llm = LLM(model=a.model, dtype="bfloat16", max_model_len=16384, gpu_memory_utilization=0.85)
    outs = llm.generate(prompts, SamplingParams(n=a.samples, temperature=0.7, top_p=0.95, max_tokens=2048, seed=0))
    result, stats = {}, {"raw": 0, "kept": 0, "bad_json": 0, "bad_dia": 0, "not_extractive": 0, "dup": 0}
    for (cid, sid, dia_text), out in zip(jobs, outs):
        kept, seen = [], set()
        for o in out.outputs:
            m = re.search(r"\{.*\}", o.text, re.S)
            try:
                probes = json.loads(m.group(0))["probes"] if m else []
            except Exception:
                stats["bad_json"] += 1
                continue
            for p in probes:
                stats["raw"] += 1
                if not isinstance(p, dict) or not all(isinstance(p.get(k), str) for k in ("question", "answer", "dia_id")):
                    stats["bad_json"] += 1; continue
                if p["dia_id"] not in dia_text:
                    stats["bad_dia"] += 1; continue
                at = toks(p["answer"])
                if a.mode == "date":
                    # resolved dates are not extractive; require a year in the answer and a time word in the turn
                    if not re.search(r"\b(19|20)\d\d\b", p["answer"]) or not TIME_WORDS.search(dia_text[p["dia_id"]]):
                        stats["not_extractive"] += 1; continue
                elif a.mode == "relation":
                    # answer from the cited turn or up to 3 turns around it; question anchored in the cited turn
                    ids = list(dia_text)
                    i = ids.index(p["dia_id"])
                    near = set().union(*(toks(dia_text[d]) for d in ids[max(0, i - 3):i + 4]))
                    qa = toks(p["question"]) - at - {"what", "when", "where", "who", "whose", "why", "how", "which", "did", "does", "do"}
                    if not at or len(at & near) / len(at) < 0.8 or len(qa & toks(dia_text[p["dia_id"]])) < 1:
                        stats["not_extractive"] += 1; continue
                elif not at or len(at & toks(dia_text[p["dia_id"]])) / len(at) < 0.8:
                    stats["not_extractive"] += 1; continue
                key = (p["dia_id"], frozenset(at))
                if key in seen:
                    stats["dup"] += 1; continue
                seen.add(key)
                kept.append({"question": p["question"], "answer": p["answer"], "dia_id": p["dia_id"], "kind": a.mode})
        stats["kept"] += len(kept)
        result.setdefault(cid, {})[str(sid)] = kept
    if a.merge_with:
        base = json.load(open(a.merge_with))
        for cid, ss in result.items():
            for sid, ps in ss.items():
                base.setdefault(cid, {}).setdefault(sid, []).extend(ps)
        result = base
    json.dump(result, open(a.out, "w"), indent=1, ensure_ascii=False)
    print("[gen_probes] stats:", stats)
    for cid, ss in result.items():
        print(f"[gen_probes] {cid}: sessions={len(ss)} probes={sum(len(v) for v in ss.values())} "
              f"per-session={[len(ss[k]) for k in sorted(ss, key=int)]}")


if __name__ == "__main__":
    main()
