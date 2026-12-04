"""Multiple choice: map a boxed value to an option letter.

The 3B model often boxes the value ("(2;3)") instead of the letter ("C") even when told not to.
If the model's own <problem> transcription lists the options and the value equals exactly one
of them, that letter is its answer (the same idea as MathVista's answer extraction). Only the
model's transcription is used, never the reference options, so a misread option still counts
against it. Runs report how many answers were mapped ("option_value").
"""
from __future__ import annotations

import re

from services.answer_match import answers_match

# "A. 2", "B) (2;3)", "**C.** x", options on one line or on separate lines
_OPTION = re.compile(r"(?:^|[\s(*])([A-D])\s*\**\s*[.):]\s*\**(.+?)(?=[\s*]+[A-D]\s*\**\s*[.):]|\n|$)", re.S)
_DELIMS = re.compile(r"\\\(|\\\)|\\\[|\\\]|\$")


def extract_options(problem: str | None) -> dict[str, str]:
    """{"A": "2", "B": "4", ...} as transcribed; {} unless all four letters were found."""
    opts: dict[str, str] = {}
    for m in _OPTION.finditer(problem or ""):
        text = _DELIMS.sub("", m.group(2)).strip().rstrip(".;,").strip()
        if text and m.group(1) not in opts:
            opts[m.group(1)] = text
    return opts if set(opts) == set("ABCD") else {}


def option_for_value(value: str, problem: str | None) -> str | None:
    """The single option whose transcribed text equals `value`, else None."""
    hits = [k for k, v in extract_options(problem).items() if answers_match(value, v).correct]
    return hits[0] if len(hits) == 1 else None
