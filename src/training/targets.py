"""Task 4.4 (option b): training targets made from the reference solutions the sources already have.

Target = the reply format of services/prompts.py:
    <problem> the problem as printed in the image </problem>
    <think></think>                      empty: the sources have no separate reasoning to put there
    1. ... 2. ... numbered steps         the reference solution, split into steps
    \\boxed{answer}                       the verified answer (not the one in the translated text)

A problem is dropped when its reference solution cannot be trusted: Chinese characters left by the
translation, a boxed answer in the translated solution that disagrees with the verified one, the
translator's own words left in ("dịch sang tiếng Việt là ..."), a translation that loops (the same 60
characters 8 or more times: correct MATH solutions repeat an expression at most about 6 times), or no steps.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from services.answer_match import answers_match
from services.parser import extract_last_boxed, parse_solution
from training.sources import SFTItem

FIGURE = "(Hình vẽ)"  # stands for an [asy] figure in <problem>: the image shows it, the text cannot describe it

_ASY = re.compile(r"\s*\[asy\].*?\[/asy\]\s*", re.S)
_HAN = re.compile(r"[\u3400-\u9fff]")
_BOXED = re.compile(r"\\boxed\s*\{")
_TRANSLATOR = re.compile(r"dịch sang tiếng|bản dịch|dịch là|translat|tiếng Anh:|###", re.I)
LOOP_WINDOW, LOOP_REPEATS = 60, 8


def max_repeats(text: str, window: int = LOOP_WINDOW) -> int:
    """How many times the most repeated `window`-character piece of text occurs without overlapping."""
    starts: dict[str, list[int]] = {}
    for i in range(len(text) - window + 1):
        starts.setdefault(text[i:i + window], []).append(i)
    best = 0
    for ps in starts.values():
        if len(ps) <= best:
            continue
        n, last = 0, -window
        for p in ps:
            if p >= last + window:
                n, last = n + 1, p
        best = max(best, n)
    return best


@dataclass(frozen=True)
class Target:
    text: str | None
    reason: str | None = None  # why there is no target


def _unbox(text: str) -> str:
    """\\boxed{x} -> x in the steps, so the only box is the final line."""
    out, i = [], 0
    for m in _BOXED.finditer(text):
        if m.start() < i:
            continue
        depth, j = 1, m.end()
        while j < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[j], 0)
            j += 1
        if depth:  # unbalanced: leave the rest as it is
            break
        out.append(text[i:m.start()])
        out.append(text[m.end():j - 1])
        i = j
    out.append(text[i:])
    return "".join(out)


def _escape_dollars(text: str) -> str:
    """GSM8K is plain text: "$15" is money, not a math delimiter."""
    return re.sub(r"(?<!\\)\$", r"\\$", text)


def problem_text(item: SFTItem) -> str:
    if item.source == "gsm8k_vi":
        return _escape_dollars(item.problem.strip())
    return _ASY.sub(f"\n{FIGURE}\n", item.problem).strip()


def split_steps(item: SFTItem) -> list[str]:
    sol = (item.ref_solution or "").strip()
    if item.source == "gsm8k_vi":
        sol = _escape_dollars(sol)
        lines = [ln.strip() for ln in sol.splitlines() if ln.strip()]
        if len(lines) == 1:  # one paragraph: a step per sentence
            lines = sentences(lines[0])
        return lines
    sol = _unbox(_ASY.sub(f"\n\n{FIGURE}\n\n", sol))
    steps: list[str] = []
    for para in re.split(r"\n\s*\n", sol):
        para = " ".join(para.split("\n")).strip()
        if para:
            steps += group_steps(sentences(para))
    return steps


_MATH_OPEN = re.compile(r"\$\$|\$|\\\[|\\\(|\\begin\{")
_MATH_CLOSE = {"$$": "$$", "$": "$", "\\[": "\\]", "\\(": "\\)"}
_NEXT_SENTENCE = re.compile(r"\s+(?=[A-ZĐÀ-Ỹ])")  # after . ! ?, the next sentence starts with a capital
MIN_STEP = 150  # characters: shorter sentences are joined into one step


def sentences(para: str) -> list[str]:
    """Split at ". " + capital letter, never inside $..$, $$..$$, \\[..\\], \\(..\\) or an environment."""
    out, start, i = [], 0, 0
    while i < len(para):
        if para.startswith("\\$", i):  # an escaped dollar is money, not math
            i += 2
            continue
        m = _MATH_OPEN.match(para, i)
        if m:
            tok = m.group()
            if tok == "\\begin{":
                name = para[m.end():para.find("}", m.end())]
                end = para.find("\\end{" + name + "}", m.end())
                i = len(para) if end < 0 else end + len(name) + 6
            else:
                end = para.find(_MATH_CLOSE[tok], m.end())
                i = len(para) if end < 0 else end + len(_MATH_CLOSE[tok])
            continue
        if para[i] in ".!?" and _NEXT_SENTENCE.match(para, i + 1):
            out.append(para[start:i + 1].strip())
            start = i + 1
        i += 1
    out.append(para[start:].strip())
    return [s for s in out if s]


def group_steps(parts: list[str]) -> list[str]:
    steps: list[str] = []
    for s in parts:
        if steps and len(steps[-1]) < MIN_STEP:
            steps[-1] += " " + s
        else:
            steps.append(s)
    if len(steps) > 1 and len(steps[-1]) < MIN_STEP // 3:  # a short last sentence joins the one before
        last = steps.pop()
        steps[-1] += " " + last
    return steps


def build_target(item: SFTItem) -> Target:
    sol = item.ref_solution or ""
    if not sol.strip():
        return Target(None, "no reference solution")
    if _HAN.search(sol) or _HAN.search(item.problem):
        return Target(None, "chinese characters")
    if _TRANSLATOR.search(sol):
        return Target(None, "translator's words in the solution")
    if max_repeats(sol) >= LOOP_REPEATS:
        return Target(None, "translation loops")
    if item.source != "gsm8k_vi":
        boxed = extract_last_boxed(sol)
        if boxed is None:
            return Target(None, "no boxed answer in the reference solution")
        if not answers_match(boxed, item.answer).correct:
            return Target(None, "reference answer differs from the verified one")
    steps = split_steps(item)
    if not steps:
        return Target(None, "no steps")
    body = "\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1))
    text = f"<problem>\n{problem_text(item)}\n</problem>\n<think>\n</think>\n{body}\n\\boxed{{{item.answer}}}"
    parsed = parse_solution(text)
    if not parsed.format_ok:
        return Target(None, "format: " + "; ".join(parsed.issues))
    if not answers_match(parsed.final_answer, item.answer).correct:
        return Target(None, "boxed answer does not parse back")
    return Target(text)
