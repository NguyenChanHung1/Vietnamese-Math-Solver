import json

import pytest

from evaluation.dataset import DEFAULT_LABELS, EvalItem, load_eval_set

ROW = {"id": "q1", "image": "images/q1.png", "source": "viexam", "format": "mcq", "gt_answer": "B"}


def _write(tmp_path, rows, images=("q1",)):
    (tmp_path / "images").mkdir()
    for name in images:
        (tmp_path / "images" / f"{name}.png").write_bytes(b"x")
    p = tmp_path / "labels.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows) + "\n")
    return p


def test_loads_and_defaults(tmp_path):
    [item] = load_eval_set(_write(tmp_path, [ROW]))
    assert item.medium == "print" and item.lang == "vi" and item.gt_problem is None
    assert item.image_path(tmp_path).is_file()


def test_filters_by_source(tmp_path):
    real = {**ROW, "id": "r1", "image": "images/r1.png", "source": "real", "format": "open", "gt_answer": "5"}
    items = load_eval_set(_write(tmp_path, [ROW, real], images=("q1", "r1")), sources={"real"})
    assert [i.id for i in items] == ["r1"]


@pytest.mark.parametrize(
    "rows, err",
    [
        ([ROW, ROW], "duplicate id"),
        ([{**ROW, "gt_answer": ""}], "labels.jsonl:1"),
        ([{**ROW, "format": "essay"}], "labels.jsonl:1"),
    ],
)
def test_rejects_bad_labels(tmp_path, rows, err):
    with pytest.raises(ValueError, match=err):
        load_eval_set(_write(tmp_path, rows))


def test_missing_image(tmp_path):
    with pytest.raises(FileNotFoundError, match="build_eval_set"):
        load_eval_set(_write(tmp_path, [ROW], images=()))
    assert load_eval_set(tmp_path / "labels.jsonl", require_images=False)


def test_committed_labels_are_valid():
    # labels.jsonl is in git, the images are not: validate the labels only.
    items = load_eval_set(DEFAULT_LABELS, require_images=False)
    viexam = [i for i in items if i.source == "viexam"]
    assert len(viexam) == 456
    assert {i.gt_answer for i in viexam} == {"A", "B", "C", "D"}
    assert all(isinstance(i, EvalItem) and i.format == "mcq" for i in viexam)
