import json

import pytest

from evaluation.dataset import DEFAULT_LABELS, EvalItem, load_eval_set, value_answer

ROW = {"id": "q1", "image": "images/q1.png", "source": "viexam", "format": "mcq", "gt_letter": "B", "gt_answer": "B"}
OPTS = {"A": "1", "B": "(2; 3)", "C": "x = 0", "D": "4"}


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
        ([{k: v for k, v in ROW.items() if k != "gt_letter"}], "without gt_letter"),
        ([{**ROW, "options": OPTS}], "is not option B"),  # answer must be the option's value
        ([{**ROW, "options": {"A": "1", "B": "2"}, "gt_answer": "2"}], "exactly A-D"),
    ],
)
def test_rejects_bad_labels(tmp_path, rows, err):
    with pytest.raises(ValueError, match=err):
        load_eval_set(_write(tmp_path, rows))


def test_excluded_questions_are_skipped_unless_asked(tmp_path):
    rows = [ROW, {**ROW, "id": "q2", "image": "images/q2.png", "meta": {"excluded": "no option is right"}}]
    labels = _write(tmp_path, rows, images=("q1", "q2"))
    assert [i.id for i in load_eval_set(labels)] == ["q1"]
    assert len(load_eval_set(labels, include_excluded=True)) == 2


def test_value_answer():
    assert value_answer({**ROW, "options": OPTS})["gt_answer"] == "(2; 3)"
    assert value_answer(dict(ROW))["gt_answer"] == "B"  # options unknown (e.g. drawn): letter stays


def test_missing_image(tmp_path):
    with pytest.raises(FileNotFoundError, match="build_eval_set"):
        load_eval_set(_write(tmp_path, [ROW], images=()))
    assert load_eval_set(tmp_path / "labels.jsonl", require_images=False)


def test_committed_labels_are_valid():
    # labels.jsonl is in git, the images are not: validate the labels only.
    items = load_eval_set(DEFAULT_LABELS, require_images=False, include_excluded=True)
    viexam = [i for i in items if i.source == "viexam"]
    assert len(viexam) == 456
    assert len(load_eval_set(DEFAULT_LABELS, require_images=False)) == 456 - 3  # not decidable: excluded
    assert {i.gt_letter for i in viexam} == {"A", "B", "C", "D"}
    assert all(isinstance(i, EvalItem) and i.format == "mcq" for i in viexam)
    # answers are values; only the questions whose options are drawings keep the letter
    letters_only = [i for i in viexam if not i.options]
    assert len(letters_only) == 2 and all(i.meta.get("options_are_figures") for i in letters_only)
    assert all(i.gt_answer == i.options[i.gt_letter] for i in viexam if i.options)
    # the file name carries the official key; 11 wrong keys were replaced, the original kept
    assert all(i.id.split("_key_")[1][0] == i.meta.get("official_letter", i.gt_letter) for i in viexam)
    replaced = [i for i in viexam if "official_letter" in i.meta]
    assert len(replaced) == 11 and all(i.meta["official_letter"] != i.gt_letter for i in replaced)
