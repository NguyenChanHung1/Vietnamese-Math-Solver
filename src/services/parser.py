"""Task 1.6: parse raw model output into problem / think / steps / final answer.

Expected format (see prompts.py):

    <problem>...</problem>
    <think>...</think>
    1. step
    2. step
    ...
    <final line containing \\boxed{answer}>

The parser never raises: it degrades gracefully and reports what it found via
`answer_parsed` (a final answer was extracted) and `format_ok` (the full format was respected).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

_BOX_CMDS = (r"\boxed", r"\fbox")
_NUMBERED = re.compile(r"^\s*(?:\*\*)?(?:(?:step|bước)\s*)?\d+\s*[.):]", re.IGNORECASE)


@dataclass
class ParsedSolution:
    problem: str | None = None
    think: str | None = None
    steps: list[str] = field(default_factory=list)
    final_answer: str | None = None
    answer_parsed: bool = False
    format_ok: bool = False
    issues: list[str] = field(default_factory=list)


def _find_boxed(text: str) -> list[tuple[int, int, str]]:
    """Return (start, end, content) of every \\boxed{...} / \\fbox{...}, handling nested braces."""
    found = []
    i = 0
    while i < len(text):
        hits = [(text.find(cmd, i), cmd) for cmd in _BOX_CMDS]
        hits = [(pos, cmd) for pos, cmd in hits if pos != -1]
        if not hits:
            break
        pos, cmd = min(hits)
        j = pos + len(cmd)
        while j < len(text) and text[j] == " ":
            j += 1
        if j >= len(text) or text[j] != "{":
            i = pos + len(cmd)
            continue
        depth, k = 0, j
        while k < len(text):
            c = text[k]
            if c == "\\":  # skip escaped char, e.g. \{ or \}
                k += 2
                continue
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    break
            k += 1
        if depth != 0:  # unbalanced -> truncated output; ignore this box
            break
        found.append((pos, k + 1, text[j + 1 : k].strip()))
        i = k + 1
    return found


def extract_last_boxed(text: str) -> str | None:
    boxes = _find_boxed(text)
    return boxes[-1][2] if boxes else None


def _extract_tag(text: str, tag: str) -> tuple[str | None, bool, str]:
    """Return (content, closed, text_without_tag). An unclosed tag swallows the rest of the text."""
    m = re.search(rf"<{tag}>(.*?)</{tag}>", text, re.DOTALL)
    if m:
        return m.group(1).strip(), True, text[: m.start()] + text[m.end() :]
    m = re.search(rf"<{tag}>(.*)", text, re.DOTALL)
    if m:
        return m.group(1).strip(), False, text[: m.start()]
    return None, False, text


def _is_answer_only(s: str) -> bool:
    """True for a short final-answer line such as 'Đáp án: \\boxed{5}' or '\\[\\boxed{5}\\]'."""
    boxes = _find_boxed(s)
    if not boxes or _NUMBERED.match(s):
        return False
    start, end, _ = boxes[-1]
    return len(s.strip()) - (end - start) < 40


def _split_steps(body: str) -> list[str]:
    """Group numbered items (with continuation lines); fall back to paragraphs."""
    lines = body.strip().splitlines()
    while lines and (not lines[-1].strip() or _is_answer_only(lines[-1])):
        lines.pop()  # the final-answer line is not a step
    body = "\n".join(lines)
    steps: list[str] = []
    current: list[str] | None = None
    for line in lines:
        if _NUMBERED.match(line):
            if current:
                steps.append("\n".join(current).strip())
            current = [line]
        elif current is not None:
            current.append(line)
    if current:
        steps.append("\n".join(current).strip())

    if not steps:
        steps = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]

    # Paragraph fallback: drop a paragraph that is only the answer (e.g. a display-math box).
    return [s for s in steps if not _is_answer_only(s)]


def parse_solution(raw: str) -> ParsedSolution:
    out = ParsedSolution()
    text = raw or ""

    out.problem, problem_closed, text = _extract_tag(text, "problem")
    out.think, think_closed, body = _extract_tag(text, "think")

    if out.problem is None:
        out.issues.append("missing <problem>")
    elif not problem_closed:
        out.issues.append("unclosed <problem>")
    if out.think is None:
        out.issues.append("missing <think>")
    elif not think_closed:
        out.issues.append("unclosed <think> (likely truncated)")

    body_answer = extract_last_boxed(body)
    if body_answer is not None:
        out.final_answer = body_answer
    else:
        # Fall back to a box anywhere (e.g. inside <think>), but flag it.
        any_answer = extract_last_boxed(raw or "")
        if any_answer is not None:
            out.final_answer = any_answer
            out.issues.append("\\boxed{} only found outside the solution body")
        else:
            out.issues.append("no \\boxed{} answer")
    out.answer_parsed = bool(out.final_answer)
    if out.final_answer == "":
        out.issues.append("empty \\boxed{}")

    out.steps = _split_steps(body) if body.strip() else []
    if not out.steps:
        out.issues.append("no solution steps")

    out.format_ok = not out.issues
    return out
