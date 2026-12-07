"""Task 4.2: find training/dev items that duplicate an evaluation question (decontamination).

ViExam has no text, only images, so its side is the VLM's own transcription of each question
(<problem> from the eval runs) plus the option texts read for scoring. Those transcriptions are
noisy, so matching is fuzzy: character 5-gram containment of the shorter text in the longer one,
after normalising LaTeX and spacing. Option sets that match exactly are a second, independent
signal (exam questions are often reworded but keep their options).
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass

N = 5

_LATEX_NOISE = re.compile(r"\\(?:left|right|displaystyle|text|mathrm|mathbb|limits|,|;|!|quad)|[\\$\s{}()\[\].,;:?!\"'`]")
_ALIASES = (("dfrac", "frac"), ("tfrac", "frac"), ("leq", "le"), ("geq", "ge"), ("−", "-"), ("–", "-"))
_QUESTION_NO = re.compile(r"^\s*(?:câu|bài|question)\s*\d+\s*[:.]?", re.I)


def normalise(text: str) -> str:
    t = unicodedata.normalize("NFC", text or "").lower()
    t = _QUESTION_NO.sub("", t)
    for a, b in _ALIASES:
        t = t.replace(a, b)
    return _LATEX_NOISE.sub("", t)


def shingles(text: str, n: int = N) -> set[str]:
    t = normalise(text)
    return {t[i:i + n] for i in range(max(len(t) - n + 1, 0))} if len(t) >= n else ({t} if t else set())


def options_key(options: dict[str, str] | None) -> frozenset[str] | None:
    """Order-free fingerprint of four options (exams shuffle them between versions)."""
    if not options or len(options) != 4:
        return None
    vals = frozenset(normalise(v) for v in options.values())
    return vals if len(vals) == 4 and all(vals) else None


@dataclass(frozen=True)
class Match:
    item_id: str
    ref_id: str
    containment: float  # share of the shorter text's shingles found in the other one
    same_options: bool
    shorter: int = 0  # shingle count of the shorter text


class DedupIndex:
    """Reference texts (the eval set) indexed by shingle for fast fuzzy lookup."""

    def __init__(self, refs: dict[str, str], ref_options: dict[str, dict[str, str]] | None = None):
        self.sh = {rid: shingles(t) for rid, t in refs.items()}
        self.inv: dict[str, set[str]] = defaultdict(set)
        for rid, s in self.sh.items():
            for g in s:
                self.inv[g].add(rid)
        self.opt = {rid: k for rid, o in (ref_options or {}).items() if (k := options_key(o))}

    def best(self, item_id: str, text: str, options: dict[str, str] | None = None) -> Match | None:
        s = shingles(text)
        if not s:
            return None
        shared = Counter(rid for g in s for rid in self.inv.get(g, ()))
        okey = options_key(options)
        best: Match | None = None
        for rid, k in sorted(shared.items()):  # sorted: ties go to the first ref id, run after run
            short = min(len(s), len(self.sh[rid]))
            m = Match(item_id, rid, round(k / short, 3), okey is not None and self.opt.get(rid) == okey, short)
            if best is None or (m.same_options, m.containment) > (best.same_options, best.containment):
                best = m
        if okey is not None and (best is None or not best.same_options):
            for rid, k in self.opt.items():
                if k == okey:
                    return Match(item_id, rid, 0.0, True, 0)
        return best


# Calibrated by reading THPTQG/ViExam pairs (data/sft/dedup_report.json): >= 0.9 were the same
# question (or one point renamed); 0.5-0.75 were the same exam *pattern* with other numbers and
# another question, which is curriculum, not contamination.
THRESHOLD = 0.8
MIN_SHINGLES = 30  # shorter texts are generic stems ("Cho hàm số y=f(x) có bảng biến thiên như sau")


def is_duplicate(m: Match | None, threshold: float = THRESHOLD, min_shingles: int = MIN_SHINGLES) -> bool:
    """Same option set, or most of a long-enough text found in the other one."""
    if m is None:
        return False
    return m.same_options or (m.containment >= threshold and m.shorter >= min_shingles)
