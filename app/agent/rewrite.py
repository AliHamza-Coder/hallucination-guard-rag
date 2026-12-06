from __future__ import annotations

import re

_PRONOUN_RE = re.compile(
    r"\b(it|its|that|this|they|them|their|those|these|he|she|him|her)\b",
    re.IGNORECASE,
)
_STARTERS = ("and ", "what about", "how about")


def is_referential(question: str) -> bool:
    """Heuristic: does the question probably depend on the previous turn?

    Short questions, pronoun references, and continuation openers trigger one
    small rewrite call. A false positive only costs a cheap completion; a false
    negative would retrieve with an ambiguous query.
    """
    text = question.strip().lower()
    if not text:
        return False
    if len(text.split()) <= 4:
        return True
    if text.startswith(_STARTERS):
        return True
    return bool(_PRONOUN_RE.search(text))
