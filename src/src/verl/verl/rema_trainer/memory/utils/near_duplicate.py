"""Lexical containment test used to merge duplicate INSERTs of one session.

Only fires when one text says (almost) nothing the other does not, so merging
keeps the longer text and loses no information. Deterministic, no API calls.
Numbers and negations must match, so "two turtles" / "three turtles" or
"likes" / "does not like" are never merged.
"""

from __future__ import annotations

import re

_STOP = {
    "a", "an", "the", "and", "or", "but", "to", "of", "in", "on", "at", "for",
    "with", "is", "was", "are", "were", "be", "been", "it", "its", "this",
    "that", "he", "she", "his", "her", "they", "their", "them", "so", "had",
    "has", "have", "as", "by", "from", "which", "who",
}
_NEGATIONS = {
    "not", "no", "never", "none", "nobody", "nothing", "without", "cannot",
    "can't", "won't", "don't", "doesn't", "didn't", "isn't", "wasn't", "aren't",
    "weren't", "hasn't", "haven't", "hadn't", "couldn't", "wouldn't", "shouldn't",
    "stopped", "quit", "longer",
}
_NUMBER_WORDS = {
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "first", "second", "third", "fourth", "fifth",
    "once", "twice",
}
MIN_WORDS = 4
MIN_CONTAINMENT = 0.9
# The test ignores word order, so a long entry about many things can contain the words of
# an unrelated fact. Longer entries are therefore compared sentence by sentence.
MAX_LONG_WORDS = 25


def _tokens(text: str) -> list:
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower().replace("’", "'"))


def _split(text: str):
    words, guards = set(), set()
    for token in _tokens(text):
        if token in _NEGATIONS or token in _NUMBER_WORDS or any(c.isdigit() for c in token):
            guards.add(token)
        elif token not in _STOP:
            words.add(token)
    return words, guards


def contained(short: str, long: str) -> bool:
    """True when `short` adds (almost) nothing to `long`."""
    if len(_split(long)[0]) > MAX_LONG_WORDS:
        parts = [p for p in re.split(r"(?<=[.!?])\s+|;\s*", long) if p.strip()]
        return any(
            len(_split(p)[0]) <= MAX_LONG_WORDS and _contained(short, p) for p in parts
        )
    return _contained(short, long)


def _contained(short: str, long: str) -> bool:
    short_words, short_guards = _split(short)
    long_words, long_guards = _split(long)
    if len(short_words) < MIN_WORDS:
        return False
    if not short_guards <= long_guards:
        return False
    # a negation that only the longer text has may flip the shared statement
    if (long_guards - short_guards) & _NEGATIONS:
        return False
    return len(short_words & long_words) / len(short_words) >= MIN_CONTAINMENT
