"""Fidelity-oriented prompts for the fact extractor and memory executor (opt-in).

Selected by environment variables read at import time of single_turn_mamrp / multi_turn_mamrp:
  REMA_FACT_PROMPT=v2        use FACT_EXTRACTOR_PROMPT_V2 (detail-preserving, image facts, 30 words)
  REMA_EXEC_PROMPT=v2        use the executor prompt with the verbatim-INSERT rule and a 30-word cap
  REMA_FACT_TIME_MODE        relative | absolute | both   (default both; needs REMA_FACT_SESSION_TIME=1
                             so the extractor sees the session date)
  REMA_FACT_STYLE=clean      v2 + "clean" writing: the fact itself, never the conversation about it (no thanks,
                             greetings, encouragement, questions asked, "X told Y that ..." framing), <= 20 words
  REMA_FACT_STYLE=event      clean writing, but one complete EVENT per entry (who, what, when, where, with whom, why,
                             outcome, and the photo that shows it kept together), <= 35 words: splitting reasons,
                             photos and simultaneous events into separate facts lost the relations questions ask about
                             (results_fact_extraction/RESULTS.md Result V)
Unset variables keep the original prompts, so earlier runs are reproduced exactly.
"""
import os

_TIME_RULES = {
    # keep what the speaker said; the answer agent sees session_time and converts later
    "relative": """TEMPORAL INFORMATION RULE:
- Keep every time expression exactly as the speaker said it ("yesterday", "last week", "in 2010", "next month").
- Do NOT convert relative times to dates; the memory system stores the session date separately.
- Never drop a time expression: it is often what a later question asks about.""",
    # resolve against the session date, store only the absolute date
    "absolute": """TEMPORAL INFORMATION RULE:
- The session date is given above the turns. Convert every relative time to an absolute date or period
  using that session date, and write ONLY the absolute form:
  "yesterday" in a 8 May 2023 session -> "on 7 May 2023"; "last week" -> "the week before 8 May 2023";
  "last year" -> "in 2022"; "next month" -> "in June 2023".
- Keep explicit dates and years exactly ("in 2010").
- Never drop a time expression: it is often what a later question asks about.""",
    # both: the phrase as said plus the resolved date
    "both": """TEMPORAL INFORMATION RULE:
- The session date is given above the turns. For every relative time, keep the phrase AND add the resolved
  absolute date in parentheses, using that session date:
  "yesterday" in a 8 May 2023 session -> "yesterday (7 May 2023)"; "last week" -> "last week (week before
  8 May 2023)"; "last year" -> "last year (2022)".
- Keep explicit dates and years exactly ("in 2010").
- Never drop a time expression: it is often what a later question asks about.""",
}

FACT_EXTRACTOR_PROMPT_V2_TEMPLATE = """You are a Personal Information Organizer. You extract facts from a conversation between two people into a memory that will later be searched to answer detailed questions about them. Questions ask about specifics: what exactly, when, where, why, with whom, how it felt, what an image showed. A fact that keeps the topic but drops the specific detail is useless.

WHAT TO EXTRACT (for BOTH speakers):
- Events and activities, with their time, place, people involved, and outcome.
- Reasons and motivations ("to clear his mind", "because the agency supports LGBTQ+ people") as their own fact.
- Descriptions and opinions with their actual content ("Joanna said 'Little Women' is about sisterhood, love, and reaching for your dreams").
- Preferences, possessions, gifts and who gave them, names of people, pets, places, books, songs, and nicknames ("Nate calls Joanna 'Jo'").
- Plans and intentions (separate from past events), jobs, health and wellness experiences (no diagnoses).
- Counts, durations and quantities exactly as stated.

IMAGES:
- Text in [Sent an image showing ...] describes a photo the speaker shared. ALWAYS write a separate fact for it,
  naming the speaker and what the photo shows, plus the context the speaker gave
  ("Evan shared a photo of a kayak, taken on a camping trip last summer").

WHAT TO SKIP:
- Greetings, thanks, compliments with no content, generic encouragement, questions that reveal no fact, common knowledge.

{time_rule}

CONTEXT TURNS:
- Turns listed under "Previous turns (context only)" were already processed. Use them ONLY to resolve who/what
  a new turn refers to (e.g. an answer to an earlier question). Do NOT extract facts from them.

FACT FORMAT:
- Third person, starting with the subject's name. No unresolved pronouns: name the person, object or place.
- ONE event, preference, reason, plan or attribute per fact. Split independent facts; keep an event's own
  time/place/people inside the same fact.
- At most 30 words. Prefer the speaker's own specific words for the key detail over a paraphrase.
- Each fact carries the `dia_id` of the turn it came from (one dia_id per fact).

EXAMPLES:
Session date: 1:56 pm on 8 May, 2023
Input:
[
  {{"speaker": "Maria", "text": "What did you do this weekend?", "dia_id": "D3:5"}},
  {{"speaker": "John", "text": "Went hiking at Mt. Tam with my sister yesterday to clear my head. Look at this view! [Sent an image showing a photo of a foggy valley at sunrise]", "dia_id": "D3:6"}}
]
Output:
{{"facts": [
  {{"speaker": "John", "dia_id": "D3:6", "fact": "{ex_time}"}},
  {{"speaker": "John", "dia_id": "D3:6", "fact": "John went hiking to clear his head"}},
  {{"speaker": "John", "dia_id": "D3:6", "fact": "John shared a photo of a foggy valley at sunrise from his Mt. Tam hike"}}
]}}

Input:
[
  {{"speaker": "Joanna", "text": "I just watched 'Little Women' and it was amazing! It's a great story about sisterhood, love, and reaching for your dreams.", "dia_id": "D3:17"}},
  {{"speaker": "Nate", "text": "Thanks Jo, that's sweet!", "dia_id": "D3:18"}}
]
Output:
{{"facts": [
  {{"speaker": "Joanna", "dia_id": "D3:17", "fact": "Joanna watched 'Little Women' and loved it"}},
  {{"speaker": "Joanna", "dia_id": "D3:17", "fact": "Joanna says 'Little Women' is about sisterhood, love, and reaching for your dreams"}},
  {{"speaker": "Nate", "dia_id": "D3:18", "fact": "Nate calls Joanna by the nickname 'Jo'"}}
]}}

Input: [{{"speaker": "John", "text": "Thanks! I really appreciate your support.", "dia_id": "D6:4"}}]
Output: {{"facts": []}}

Do not copy facts from these examples. Return valid JSON with the single top-level key "facts"; return {{"facts": []}} if nothing qualifies."""

_EXAMPLE_TIME = {
    "relative": "John went hiking at Mt. Tam with his sister yesterday",
    "absolute": "John went hiking at Mt. Tam with his sister on 7 May 2023",
    "both": "John went hiking at Mt. Tam with his sister yesterday (7 May 2023)",
}


_EVENT_EXAMPLE = {
    "relative": "John hiked Mt. Tam with his sister yesterday to clear his head and shared a photo of a foggy valley at sunrise from the hike",
    "absolute": "John hiked Mt. Tam with his sister on 7 May 2023 to clear his head and shared a photo of a foggy valley at sunrise from the hike",
    "both": "John hiked Mt. Tam with his sister yesterday (7 May 2023) to clear his head and shared a photo of a foggy valley at sunrise from the hike",
}


def time_mode() -> str:
    mode = os.environ.get("REMA_FACT_TIME_MODE", "both").strip().lower()
    if mode not in _TIME_RULES:
        raise ValueError(f"REMA_FACT_TIME_MODE must be one of {sorted(_TIME_RULES)}, got {mode!r}")
    return mode


_CLEAN_RULES = """CLEAN WRITING (CRITICAL):
- Write the fact itself, not the conversation about it.
  Good: "Joanna's first screenplay was rejected by a film festival"
  Bad:  "Joanna told Nate that her screenplay was rejected and thanked him for his support"
- NEVER store, not even as part of a longer fact: thanks, greetings, goodbyes, compliments, encouragement or
  support ("will keep pushing", "means a lot"), agreement, or questions one speaker asked the other.
- Drop the framing verbs "said", "told", "mentioned", "shared that" unless the act of saying is itself the fact.
- One fact per entry, at most 20 words. Keep the specific detail (name, date, reason, object, place, photo content).
- Lists: if a speaker names several items (games, books, places, foods, activities), keep EVERY item, splitting into
  several facts if needed. Never drop a clause that carries a detail (what exactly, why, with whom, when).
- Name the object, not a placeholder: write "Calvin works on a shiny orange car to chill out", not "the project".

"""


_EVENT_RULES = """EVENT-LEVEL MEMORY (CRITICAL):
- Each fact is ONE complete event, preference or attribute, written as a self-contained sentence that keeps
  together everything that belongs to it: who, what exactly, when, where, with whom, why, how it went, and
  the photo that shows it. Do NOT split a reason, a time, a companion or a photo into a separate fact.
  Good: "John hiked Mt. Tam with his sister yesterday (7 May 2023) to clear his head and shared a photo of a foggy valley at sunrise"
  Bad:  "John went hiking" / "John went hiking to clear his head" / "John shared a photo of a foggy valley"
- Keep relations explicit: what happened at the same time ("while Nate was winning a tournament"), what a
  favorite or a choice is ("Evan's favorite thing to paint is sunsets over the ocean"), who something belongs to.
- Write a new fact only for a genuinely different event; do not restate the same event in several entries.
- Name every person and object; an entry must make sense when read alone, months later.

"""

# REMA_EVENT_SUBJECT_FIRST=1 (event style only): answer agents confused the two speakers' similar events
# (results_fact_extraction/RESULTS.md Result X1), so the person an entry is about comes first, always by name.
_SUBJECT_RULES = """SUBJECT FIRST:
- Begin every fact with the name of the person who did, said, owns or prefers it ("Maria ran a 5K charity run ..."),
  never with "he", "she", "they" or the other speaker. If both speakers did it, name both.
- Keep the absolute date next to every relative time expression; it is the date of the event itself.

"""

# REMA_PROFILE=1 (event style only, Plan A2): besides events, the extractor emits short PROFILE facts and the executor
# keeps one PROFILE entry per person + topic, extended by UPDATE (untrained profiles misfiled items, Plan A1).
_PROFILE_TOPICS = ("hobbies, pets, family, places visited, books movies music shows, food and drink, jobs and career, "
                   "creative works, events attended, health and injuries, ways to relax or cope, goals and plans, "
                   "recommendations given, gifts and possessions, likes and dislikes")
_PROFILE_FACT_RULES = """PROFILE FACTS (in addition to the event facts):
- When a turn adds an item to a recurring topic of a person, ALSO output one extra fact written exactly as
  "PROFILE <Person> | <topic>: <item>", e.g. "PROFILE Dave | hobbies: photography",
  "PROFILE Jolene | pets: snake named Seraphim", "PROFILE Jon | events attended: car show (12 Mar 2023)".
- <topic> must be one of: """ + _PROFILE_TOPICS + """.
- <item> is a short noun phrase of 1-6 words with names and titles exact; add the date when the item can repeat.
- Most turns have no profile item. Never put a sentence, a feeling or a photo description in a profile fact.

"""
_PROFILE_EXEC_RULES = """PROFILE RULE:
- A fact starting with "PROFILE <Person> | <topic>:" belongs to that person's profile list for that topic.
- If a memory "PROFILE <same Person> | <same topic>: ..." exists, UPDATE it: keep every existing item and append the
  new item after "; " (skip it if already listed). Otherwise INSERT the fact text exactly.
- PROFILE entries may be up to 80 words; never DELETE a PROFILE entry; never merge a PROFILE entry with an event entry.

"""


def profile_on() -> bool:
    return os.environ.get("REMA_PROFILE", "0") == "1" and style() == "event"


def style() -> str:
    return os.environ.get("REMA_FACT_STYLE", "").strip().lower()


def fact_extractor_prompt_v2() -> str:
    mode = time_mode()
    out = FACT_EXTRACTOR_PROMPT_V2_TEMPLATE.format(time_rule=_TIME_RULES[mode], ex_time=_EXAMPLE_TIME[mode]).strip()
    if style() == "clean":
        out = out.replace("- At most 30 words.", "- At most 20 words.")
        out = out.replace("FACT FORMAT:", _CLEAN_RULES + "FACT FORMAT:", 1)
        assert "CLEAN WRITING" in out and "At most 20 words" in out
    elif style() == "event":
        clean = _CLEAN_RULES.replace("- One fact per entry, at most 20 words.", "- At most 35 words per entry.")
        out = out.replace("- Reasons and motivations (\"to clear his mind\", \"because the agency supports LGBTQ+ people\") as their own fact.",
                          "- Reasons and motivations (\"to clear his mind\", \"because the agency supports LGBTQ+ people\"), inside the event they explain.")
        out = out.replace("""- ONE event, preference, reason, plan or attribute per fact. Split independent facts; keep an event's own
  time/place/people inside the same fact.
- At most 30 words.""", """- ONE complete event, preference, plan or attribute per fact, with its own time, place, people, reason,
  outcome and photo inside the same fact.
- At most 35 words.""")
        john = [l for l in out.splitlines() if l.startswith('  {"speaker": "John", "dia_id": "D3:6"')]
        assert len(john) == 3, john
        out = out.replace("\n".join(john), '  {"speaker": "John", "dia_id": "D3:6", "fact": "' + _EVENT_EXAMPLE[mode] + '"}')
        jo = [l for l in out.splitlines() if l.startswith('  {"speaker": "Joanna", "dia_id": "D3:17"')]
        assert len(jo) == 2, jo
        out = out.replace("\n".join(jo), '  {"speaker": "Joanna", "dia_id": "D3:17", "fact": "Joanna watched \'Little Women\', loved it, '
                          'and says it is about sisterhood, love, and reaching for your dreams"},')
        rules = _EVENT_RULES + (_SUBJECT_RULES if os.environ.get("REMA_EVENT_SUBJECT_FIRST", "0") == "1" else "")
        rules += _PROFILE_FACT_RULES if profile_on() else ""
        out = out.replace("FACT FORMAT:", clean + rules + "FACT FORMAT:", 1)
        assert "EVENT-LEVEL MEMORY" in out and "At most 35 words." in out and "inside the event they explain" in out
    return out


_VERBATIM_RULE = """FIDELITY RULE (enforced before all other rules):
- For INSERT, copy the fact text as given (light edits only to fit the length limit). Do NOT summarize away
  reasons, descriptions, names, image content, dates or time expressions.
- For UPDATE, the merged content must keep every specific detail of both the old memory and the new fact;
  if it cannot fit, INSERT the new fact instead.

"""


def executor_prompt_v2(base_prompt: str) -> str:
    """Original executor prompt with the fidelity rule prepended; 30-word cap (20 with REMA_FACT_STYLE=clean)."""
    cap = {"clean": "20", "event": "35"}.get(style(), "30")
    out = base_prompt.replace("MUST be at most 20 words", f"MUST be at most {cap} words")
    out = out.replace("If you cannot express a fact in 20 words", f"If you cannot express a fact in {cap} words")
    anchor = "CONTENT LENGTH RULE"
    if anchor not in out or f"at most {cap} words" not in out:
        raise RuntimeError("executor_prompt_v2: base executor prompt changed; update the replacements")
    rule = _VERBATIM_RULE + (_PROFILE_EXEC_RULES if profile_on() else "")
    if style() in ("clean", "event"):
        rule += ("CLEAN RULE: never write thanks, greetings, compliments, encouragement or questions asked into `content`, "
                 "and drop 'X said/told Y that' framing; skip (NO OPERATION) a fact that is only a dialogue act.\n\n")
    return out.replace(anchor, rule + anchor, 1)


def apply_overrides(ns: dict) -> None:
    """Swap MEMORY_REASONER_PROMPT / MEMORY_EXECUTOR_PROMPT in a prompt module namespace per env flags."""
    if os.environ.get("REMA_FACT_PROMPT", "").strip().lower() == "v2":
        ns["MEMORY_REASONER_PROMPT"] = fact_extractor_prompt_v2()
        print(f"[fact_prompts_v2] fact extractor prompt = v2 (time mode {time_mode()}, style {style() or 'default'})")
    if os.environ.get("REMA_EXEC_PROMPT", "").strip().lower() == "v2":
        ns["MEMORY_EXECUTOR_PROMPT"] = executor_prompt_v2(ns["MEMORY_EXECUTOR_PROMPT"])
        print(f"[fact_prompts_v2] executor prompt = v2 (verbatim insert, style {style() or 'default'})")
