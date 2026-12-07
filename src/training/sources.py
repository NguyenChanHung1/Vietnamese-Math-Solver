"""Task 4.1: normalise the source datasets into one schema (SFTItem).

Every item carries the reference answer as a *value* ("570", "\\frac{2\\sqrt{11}-3}{3}"); for
multiple choice the letter is kept alongside (answer_letter) and the options in `choices`.
Reference solutions, when the source has them, are kept for Task 4.4 (rewriting into our format).
"""
from __future__ import annotations

import hashlib
import re
from typing import Any

from pydantic import BaseModel, Field

from services.parser import extract_last_boxed


class SFTItem(BaseModel):
    id: str
    source: str  # gsm8k_vi | math_vi | thptqg
    origin_split: str  # split in the source dataset
    problem: str  # Vietnamese problem text
    choices: dict[str, str] | None = None  # MCQ options A-D
    answer: str = Field(min_length=1)  # reference answer as a value
    answer_letter: str | None = None  # MCQ only
    ref_solution: str | None = None  # Vietnamese reference solution, if the source has one
    meta: dict[str, Any] = Field(default_factory=dict)


def _short_hash(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()[:10]


def from_gsm8k_vi(row: dict, split: str) -> SFTItem | None:
    """namfam/gsm8k-vietnamese: problem, solution ("Solution:\\nReason:\\n...\\nAnswer:\\nN"), answer.

    GSM8K problems are one paragraph. About 1% of the translations carry more after a line break: the
    translator's own solution, an English back-translation or "### Output:" blocks. A problem image with
    its solution in it would teach copying, so any problem with a line break is dropped.
    """
    answer = str(row.get("answer") or "").strip().replace(",", "")
    problem = (row.get("problem") or "").strip()
    if not answer or not problem or "\n" in problem:
        return None
    sol = row.get("solution") or ""
    sol = re.sub(r"^\s*Solution:\s*(Reason:)?\s*", "", sol)
    sol = re.sub(r"\s*Answer:\s*\S+\s*$", "", sol).strip()
    return SFTItem(
        id=f"gsm8kvi_{split}_{row['index']}", source="gsm8k_vi", origin_split=split,
        problem=problem, answer=answer, ref_solution=sol or None,
    )


def from_math_vi(row: dict, split: str, subject: str) -> SFTItem | None:
    """ura-hcmut/Vietnamese-MATH: the answer is the last \\boxed{} of the original English solution
    (the translation sometimes damages LaTeX)."""
    answer = extract_last_boxed(row.get("solution") or "")
    problem = (row.get("problem_vi") or "").strip()
    if not answer or not problem:
        return None
    return SFTItem(
        id=f"mathvi_{subject}_{split}_{_short_hash(row['problem'])}", source="math_vi", origin_split=split,
        problem=problem, answer=answer.strip(), ref_solution=(row.get("solution_vi") or "").strip() or None,
        meta={"subject": subject, "level": row.get("level"), "type": row.get("type")},
    )


_CHOICE = re.compile(r"^\s*\(?([A-D])[.):]\s*(.*)$", re.S)
# The exam set's LaTeX went through a JSON escape twice or not at all: "\big" became backspace + "ig",
# "\frac" form feed + "rac", "\text" tab + "ext", and some commands carry a doubled backslash ("60^\\\\circ" for "60^\\circ").
_LOST_ESCAPE = re.compile(r"[\x07\x08\x0b\x0c]|[\t\r](?=[a-z])")
_ESCAPES = {"\x07": "\\a", "\x08": "\\b", "\x0b": "\\v", "\x0c": "\\f", "\t": "\\t", "\r": "\\r"}
_DOUBLED = re.compile(r"\\\\(?=[A-Za-z%])")
_GARBAGE = re.compile(r"[\x00-\x08\x0b-\x1f]")


def repair_latex(text: str) -> str | None:
    """Undo the escape damage above; None when other control characters remain (terminal colour codes)."""
    text = _LOST_ESCAPE.sub(lambda m: _ESCAPES[m.group()], text)
    if "\\begin" not in text:  # outside environments a line break "\\" never comes before a letter
        text = _DOUBLED.sub(r"\\", text)
    return None if _GARBAGE.search(text) else text


def from_thptqg(row: dict) -> SFTItem | None:
    """Intelligent-Internet/Vietnamese-Entrance-Exam, math only: Vietnamese national exam questions.

    answer is "\\boxed{value}"; vi_choices, when present, is a list like ["A. 1", "B. 2", ...].
    """
    if row.get("domain") != "math":
        return None
    answer = extract_last_boxed(row.get("answer") or "") or (row.get("answer") or "").strip()
    problem = repair_latex((row.get("vi_problem") or "").strip())
    if not answer or not problem:
        return None
    choices = None
    letter = None
    raw = row.get("vi_choices")
    if isinstance(raw, list) and len(raw) == 4:
        parsed = [_CHOICE.match(str(c)) for c in raw]
        if all(parsed):
            choices = {m.group(1): m.group(2).strip().rstrip(".").strip() for m in parsed}
            if set(choices) != set("ABCD"):
                choices = None
    if choices and re.fullmatch(r"[A-D]", answer.strip()):
        letter = answer.strip()
        answer = choices[letter]
    return SFTItem(
        id=f"thptqg_{row['id'][:12]}", source="thptqg", origin_split="train",
        problem=problem, choices=choices, answer=answer.strip(), answer_letter=letter,
        meta={"exam": row.get("source")},
    )
