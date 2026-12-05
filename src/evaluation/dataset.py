"""Task 3.1: the evaluation set in data/eval/ (built by scripts/build_eval_set.py).

labels.jsonl holds one question per line; `image` is relative to the labels file.
Add your own photos by appending lines with "source": "real" (the build script keeps them).
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from core.config import PROJECT_ROOT

DEFAULT_LABELS = PROJECT_ROOT / "data" / "eval" / "labels.jsonl"


class EvalItem(BaseModel):
    id: str
    image: str
    source: str
    format: Literal["mcq", "open"]
    medium: Literal["print", "photo", "handwritten"] = "print"
    lang: str = "vi"
    gt_answer: str = Field(min_length=1)
    gt_problem: str | None = None
    options: dict[str, str] | None = None  # MCQ options A-D as printed (scripts/extract_options.py)
    meta: dict = Field(default_factory=dict)

    def image_path(self, root: Path) -> Path:
        return root / self.image


def load_eval_set(
    labels: Path = DEFAULT_LABELS, *, sources: set[str] | None = None, require_images: bool = True
) -> list[EvalItem]:
    """Read labels.jsonl. Fails loudly on bad lines, duplicate ids or missing images."""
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
        if require_images and not item.image_path(labels.parent).is_file():
            raise FileNotFoundError(
                f"{labels}:{n}: missing {item.image}; run scripts/build_eval_set.py"
            )
        items.append(item)
    return items

