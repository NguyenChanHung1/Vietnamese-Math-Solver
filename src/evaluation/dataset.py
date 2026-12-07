"""Task 3.1: the evaluation set in data/eval/ (built by scripts/build_eval_set.py).

labels.jsonl holds one question per line; `image` is relative to the labels file.
Add your own photos by appending lines with "source": "real" (the build script keeps them).

Answers are values, as in the SFT data: for multiple choice `gt_answer` is the text of the correct
option ("(-1;3)", "x = 0", or a statement), and the letter is kept apart in `gt_letter`. Only a
question whose options are pictures (no text to give) keeps the letter as its answer.

Corrections after review (docs/eval_data.md): option texts fixed from the image, official keys
that are wrong replaced (the original kept in meta.official_letter), and questions with no
correct option or not decidable from the image marked meta.excluded (not scored).
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from core.config import PROJECT_ROOT

DEFAULT_LABELS = PROJECT_ROOT / "data" / "eval" / "labels.jsonl"


class EvalItem(BaseModel):
    id: str
    image: str
    source: str
    format: Literal["mcq", "open"]
    medium: Literal["print", "photo", "handwritten"] = "print"
    lang: str = "vi"
    gt_answer: str = Field(min_length=1)  # a value; for MCQ the text of the correct option
    gt_letter: Literal["A", "B", "C", "D"] | None = None  # MCQ only
    gt_problem: str | None = None
    options: dict[str, str] | None = None  # MCQ options A-D as printed (scripts/extract_options.py)
    meta: dict = Field(default_factory=dict)

    @model_validator(mode="after")
    def _answer_is_the_option_value(self) -> EvalItem:
        if self.format == "mcq" and self.gt_letter is None:
            raise ValueError("multiple-choice question without gt_letter")
        if self.options is not None:
            if sorted(self.options) != ["A", "B", "C", "D"]:
                raise ValueError(f"options must be exactly A-D, got {sorted(self.options)}")
            if self.gt_answer != self.options[self.gt_letter]:
                raise ValueError(f"gt_answer {self.gt_answer!r} is not option {self.gt_letter} "
                                 f"{self.options[self.gt_letter]!r}")
        return self

    def image_path(self, root: Path) -> Path:
        return root / self.image


def value_answer(row: dict) -> dict:
    """Set a label row's gt_answer to the value of its correct option (when the options are known)."""
    if row.get("gt_letter") and row.get("options"):
        row["gt_answer"] = row["options"][row["gt_letter"]]
    return row


def load_eval_set(
    labels: Path = DEFAULT_LABELS, *, sources: set[str] | None = None, require_images: bool = True,
    include_excluded: bool = False,
) -> list[EvalItem]:
    """Read labels.jsonl. Fails loudly on bad lines, duplicate ids or missing images.

    Questions marked meta.excluded are left out unless include_excluded (re-scoring old runs).
    """
    items, seen = [], set()
    for n, line in enumerate(labels.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = EvalItem.model_validate_json(line)
        except ValueError as e:
            raise ValueError(f"{labels}:{n}: {e}") from e
        if item.id in seen:
            raise ValueError(f"{labels}:{n}: duplicate id {item.id}")
        seen.add(item.id)
        if sources and item.source not in sources:
            continue
        if item.meta.get("excluded") and not include_excluded:
            continue
        if require_images and not item.image_path(labels.parent).is_file():
            raise FileNotFoundError(
                f"{labels}:{n}: missing {item.image}; run scripts/build_eval_set.py"
            )
        items.append(item)
    return items

