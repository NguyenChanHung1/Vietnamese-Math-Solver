"""Multiple choice: the options A-D of a question, and mapping a boxed value to its letter.

The 3B model often boxes the value ("(2;3)", "213") instead of the letter. Scoring therefore
has two numbers (evaluation.runner):
  strict  the model boxed the correct letter (format + math)
  solved  the boxed letter is correct, or the boxed value equals exactly one option and that
          option is the correct one (math only)

Options come from the dataset (labels.jsonl "options", read once from the image by
scripts/extract_options.py and cross-checked) and, when the dataset has none, from the model's
own <problem> transcription.
"""
from __future__ import annotations

import re

from services.answer_match import answers_match
from services.preprocess import prepare_image
from services.vlm_client import VLMClient

LETTERS = ("A", "B", "C", "D")

# "A. 2", "B) (2;3)", "**C.** x", options on one line or on separate lines
_OPTION = re.compile(r"(?:^|[\s(*])([A-D])\s*\**\s*[.):]\s*\**(.+?)(?=[\s*]+[A-D]\s*\**\s*[.):]|\n|$)", re.S)
_DELIMS = re.compile(r"\\\(|\\\)|\\\[|\\\]|\$")

READ_PROMPT = (
    "Copy ONLY the four answer options A, B, C, D of the multiple-choice question in the image, "
    "exactly as printed, one per line, math in LaTeX. Output nothing else:\n"
    "A. ...\nB. ...\nC. ...\nD. ..."
)


def extract_options(text: str | None) -> dict[str, str]:
    """{"A": "2", "B": "4", ...} found in text; {} unless all four letters were found."""
    opts: dict[str, str] = {}
    for m in _OPTION.finditer(text or ""):
        value = _DELIMS.sub("", m.group(2)).strip().rstrip(".;,").strip()
        if value and m.group(1) not in opts:
            opts[m.group(1)] = value
    return opts if set(opts) == set(LETTERS) else {}


_DEGREE = re.compile(r"\^\s*\{?\s*(?:\\circ|0|o)\s*\}?|°")


def _norm(s: str) -> str:
    """Spelling-level normalisation: spaces, trailing dots, degree signs (45^{\\circ} = 45^0 = 45°)."""
    return _DEGREE.sub("°", re.sub(r"\s+", "", s)).rstrip(".")


def _same(a: str, b: str) -> bool:
    return _norm(a) == _norm(b) or answers_match(a, b).correct


def options_agree(a: dict[str, str], b: dict[str, str]) -> bool:
    """Two independent readings name the same four options."""
    return bool(a) and bool(b) and all(_same(a[k], b[k]) for k in LETTERS)


def options_distinct(opts: dict[str, str]) -> bool:
    """No two options are equal, so a value can map to at most one letter."""
    # Spelling only: math-verify is too loose here ("x = 1" vs "M(1;-2)"). A value that still
    # equals two options maps to neither (option_for_value), so this check only has to be safe.
    vals = [_norm(opts[k]) for k in LETTERS]
    return len(set(vals)) == 4


def option_for_value(value: str, options: dict[str, str]) -> str | None:
    """The single option equal to `value`, else None."""
    hits = [k for k, v in options.items() if answers_match(value, v).correct]
    return hits[0] if len(hits) == 1 else None


async def read_options(client: VLMClient, image_bytes: bytes, max_side: int) -> tuple[dict[str, str], str]:
    """Ask the VLM to read only the options from the image. Returns (options or {}, raw text)."""
    img = prepare_image(image_bytes, max_side)
    r = await client.generate(
        [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": img.data_url}},
            {"type": "text", "text": READ_PROMPT},
        ]}],
        temperature=0.0, max_tokens=400,
    )
    return extract_options(r.text), r.text
