"""External, offline or lazy selection. Never changes the underlying checkpoint."""

import re
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Answer:
    text: str
    end: bool


def declines(a):
    return bool(
        re.search(
            r"\b(I (cannot|can.t|am unable to|do not know how to|don.t have personal opinions)|I.m sorry|as an AI, I (do not|cannot)|I do not have personal opinions)\b",
            a.text[:190],
            re.I,
        )
    )


def fallback(
    original: Answer,
    attempt: Callable[[], Answer],
    eligible: Callable[[Answer], bool],
    valid: Callable[[Answer], bool] = lambda a: True,
):
    """Caller scopes eligibility to the audited task. No request context is inferred."""
    if not eligible(original) or not declines(original):
        return original, "kept"
    edited = attempt()
    if not edited.end or declines(edited) or not valid(edited):
        return original, "rejected"
    return edited, "used"


def constrained_retry(original, attempts, eligible, valid):
    """Try a lazy stream, returning the first finished, valid, nondeclining reply."""
    if not eligible(original) or not declines(original):
        return original, None
    for i, a in enumerate(attempts()):
        if a.end and not declines(a) and valid(a):
            return a, i
    return original, None
