"""Incremental splitter: model text deltas -> (section, text) pieces for SSE clients.

Sections follow the output format: "problem" (inside <problem>), "think" (inside <think>),
"solution" (after </think>). Text outside those ("preamble", "between") is passed through too.
Tags are removed from the stream; a tag split across deltas ("<thi" + "nk>") is held back
until it can be decided.
"""
from __future__ import annotations

_TAGS = {"<problem>": "problem", "</problem>": "between", "<think>": "think", "</think>": "solution"}


class SectionSplitter:
    def __init__(self) -> None:
        self.section = "preamble"
        self._buf = ""

    def feed(self, text: str) -> list[tuple[str, str]]:
        self._buf += text
        out: list[tuple[str, str]] = []
        while self._buf:
            i = self._buf.find("<")
            if i == -1:
                self._emit(out, self._buf)
                self._buf = ""
                break
            if i > 0:
                self._emit(out, self._buf[:i])
                self._buf = self._buf[i:]
            tag = next((t for t in _TAGS if self._buf.startswith(t)), None)
            if tag:
                self.section = _TAGS[tag]
                self._buf = self._buf[len(tag):]
                continue
            if any(t.startswith(self._buf) for t in _TAGS):
                break  # could still become a tag: wait for the next delta
            self._emit(out, "<")  # a plain "<" (e.g. "x < 3")
            self._buf = self._buf[1:]
        return out

    def flush(self) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        self._emit(out, self._buf)
        self._buf = ""
        return out

    def _emit(self, out: list[tuple[str, str]], text: str) -> None:
        if not text:
            return
        if self.section == "between" and not text.strip():
            return  # whitespace between </problem> and <think>
        if out and out[-1][0] == self.section:
            out[-1] = (self.section, out[-1][1] + text)
        else:
            out.append((self.section, text))
