"""Check of the final answer against what really happened in the run (rules, no second model).

It catches two false statements an operator could act on: an incident id that no tool ever returned, and a claim that
an incident was created when nothing was written. It reads English only and does not judge the rest of the answer.
"""

from __future__ import annotations

import re

from app.schemas.llm import Message

_ID = re.compile(r"\bINC-\d+\b")
_CLAIM = re.compile(
    r"\bincident(?:\s+INC-\d+)?\s+(?:has\s+been|was)\s+(?:successfully\s+)?(?:created|opened|filed)\b"
    r"|\bI(?:\s+have|'ve)?\s+(?:successfully\s+)?(?:created|opened|filed)\s+(?:an?\s+|the\s+|this\s+)?(?:new\s+)?incident\b",
    re.I,
)
_NEGATION = re.compile(r"\b(?:no|not|never|without|cannot)\b|n't", re.I)


def check_answer(answer: str, objective: str, messages: list[Message], wrote: bool) -> str | None:
    """Return what is wrong with the answer, or None."""
    known = set(_ID.findall(objective))
    for m in messages:
        if m.role == "tool":
            known.update(_ID.findall(m.content))
    if unknown := sorted(set(_ID.findall(answer)) - known):
        return f"the answer mentions {', '.join(unknown)}, which no tool returned"
    if not wrote:
        for sentence in re.split(r"(?<=[.!?])\s+|\n", answer):
            if _CLAIM.search(sentence) and not _NEGATION.search(sentence):
                return "the answer says an incident was created, but no incident was created in this run"
    return None
