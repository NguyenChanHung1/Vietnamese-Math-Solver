"""Task 3.2: is the model's final answer equal to the reference answer?

Used by the eval harness (task 3.3) and later as the verifiable reward for GRPO (Phase 6),
so it must accept genuinely equal answers and reject everything else.

Layers, in order:
  1. multiple choice: the reference is a single letter A-F -> compare the letter only
  2. Vietnamese number formatting: "2,5" (comma between digits, no space) is 2.5
  3. symbolic: math-verify (sympy underneath) handles fractions, roots, sets of roots
     ("2, 3" == "x=2, x=3"), tuples, intervals ("(1;3)"), units ("5 cm"), expressions
  4. rounding: "78.5" == 25*pi, "0.33" == 1/3, but only when the prediction itself shows
     decimals and is within 1% (an integer guess like "3" never matches 3.4)
  5. normalised string equality as a last resort
"""
from __future__ import annotations

import math
import re
import threading
from dataclasses import dataclass
from typing import Literal

from math_verify import parse, verify

Method = Literal["choice", "symbolic", "rounding", "string", "none"]

_CHOICE = re.compile(r"^[A-F]$")
_PRED_CHOICE = re.compile(
    r"^\s*(?:(?:đáp\s*án|answer|chọn)\s*:?\s*)?\(?\s*([A-F])\s*\)?(?:\s*[.:)]|\s|$)", re.IGNORECASE
)
_TEXT_WRAP = re.compile(r"\\(?:text|mathrm|textbf|mathbf)\s*\{([^{}]*)\}")
_DECIMAL_COMMA = re.compile(r"(?<=\d),(?=\d)")
_DECIMALS = re.compile(r"(?<![\w.])-?\d+\.(\d+)(?![\w.])")
REL_TOL = 0.01
# Only known units are stripped, so "2x" is never turned into "2".
_UNITS = r"(?:mm|cm|dm|km|m|ha|g|kg|ml|l|lít|s|giây|phút|giờ|h|ngày|đồng|đ|độ|°|rad|đvdt|đvtt|%)"
_NUMBER_END = re.compile(r"(?:\d|\}|\\pi)\s*$")
_TRAILING_UNIT = re.compile(rf"\s*\(?{_UNITS}(?:\s*\^\s*\{{?[23]\}}?)?\)?\s*\.?$", re.IGNORECASE)


@dataclass(frozen=True)
class MatchResult:
    correct: bool
    method: Method


def _unwrap_text(s: str) -> str:
    return _TEXT_WRAP.sub(r"\1", s)


def _clean(s: str) -> str:
    s = _unwrap_text(s).strip().strip("$").strip()
    s = _DECIMAL_COMMA.sub(".", s)
    m = _TRAILING_UNIT.search(s)
    # A unit must follow a number: "5 cm", "462\\pi (cm^3)", but not the parameter in "x+m".
    if m and _NUMBER_END.search(s[: m.start()]):
        return s[: m.start()].strip()
    return s


def choice_letter(pred: str) -> str | None:
    """The option letter a prediction picks ("D", "(B)", "C. 462", "Đáp án: A"), or None."""
    m = _PRED_CHOICE.match(_unwrap_text(pred).strip().strip("$"))
    return m.group(1).upper() if m else None


def _timeout() -> int | None:
    # math-verify enforces timeouts with SIGALRM, which only works in the main thread.
    return 5 if threading.current_thread() is threading.main_thread() else None


def _parse(s: str) -> list:
    return parse(f"${s}$", parsing_timeout=_timeout())


def _as_float(exprs: list) -> float | None:
    for e in exprs:
        if isinstance(e, str):
            continue
        try:
            if getattr(e, "free_symbols", None):
                continue
            v = float(e.evalf())
        except (TypeError, ValueError, AttributeError):
            continue
        if math.isfinite(v):
            return v
    return None


def _rounding_match(pred: str, pred_exprs: list, gold_exprs: list) -> bool:
    m = _DECIMALS.fullmatch(pred.strip())
    if not m:
        return False  # only a plain decimal number may claim rounding tolerance
    p, g = _as_float(pred_exprs), _as_float(gold_exprs)
    if p is None or g is None:
        return False
    if round(g, len(m.group(1))) != round(p, len(m.group(1))):
        return False
    return abs(p - g) <= REL_TOL * max(abs(g), 1e-12)


def _normalise_string(s: str) -> str:
    return re.sub(r"\s+|\\[,;:! ]|\\left|\\right", "", s).lower()


def answers_match(pred: str | None, gold: str | None) -> MatchResult:
    if not pred or not gold or not pred.strip() or not gold.strip():
        return MatchResult(False, "none")

    gold_c = _clean(gold)
    if _CHOICE.match(gold_c.upper()):
        return MatchResult(choice_letter(pred) == gold_c.upper(), "choice")

    pred_c = _clean(pred)
    try:
        gold_exprs, pred_exprs = _parse(gold_c), _parse(pred_c)
        if gold_exprs and pred_exprs and verify(gold_exprs, pred_exprs, timeout_seconds=_timeout()):
            return MatchResult(True, "symbolic")
        if _rounding_match(pred_c, pred_exprs, gold_exprs):
            return MatchResult(True, "rounding")
    except Exception:  # noqa: BLE001 - a parser crash must not crash an eval run
        pass

    if _normalise_string(pred_c) == _normalise_string(gold_c):
        return MatchResult(True, "string")
    return MatchResult(False, "none")
