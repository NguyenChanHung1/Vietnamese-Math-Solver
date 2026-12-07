import json

import pytest

from core.config import Settings, VLMConfig
from evaluation.dataset import EvalItem
from evaluation.options import extract_options, option_for_value, options_agree, options_distinct
from evaluation.runner import CONFIGS, ablation_table, check_config, outcome, rescore, run_eval, run_name, select
from conftest import FakeVLM, png_bytes

PROBLEM = "Tìm $m$.\nA. $(5;6)$.   B. $(4;5)$.\nC. \\( (2;3) \\).   D. 8"


OPTS = {"A": "(5;6)", "B": "(4;5)", "C": "(2;3)", "D": "8"}


def _item(i=1, gt="C", fmt="mcq", options=None):
    """MCQ: gt is the letter (the answer becomes its option's value); open: gt is the answer."""
    if fmt == "open":
        return EvalItem(id=f"q{i}", image=f"images/q{i}.png", source="viexam", format=fmt, gt_answer=gt)
    return EvalItem(id=f"q{i}", image=f"images/q{i}.png", source="viexam", format=fmt, gt_letter=gt,
                    gt_answer=options[gt] if options else gt, options=options)


def test_extract_options_inline_and_multiline():
    assert extract_options(PROBLEM) == {"A": "(5;6)", "B": "(4;5)", "C": "(2;3)", "D": "8"}
    assert extract_options("A. 1  B. 2  C. 3") == {}  # incomplete -> not trusted
    assert extract_options(None) == {}


def test_option_for_value_needs_a_unique_match():
    assert option_for_value("(2; 3)", OPTS) == "C"
    assert option_for_value("8.0", OPTS) == "D"
    assert option_for_value("7", OPTS) is None
    assert option_for_value("2", {"A": "2", "B": "2", "C": "3", "D": "4"}) is None
    assert option_for_value("2", {}) is None


def test_two_readings_must_agree_and_be_distinct():
    other = {"A": "(5; 6)", "B": "(4;5)", "C": "(2;3)", "D": "8"}  # spacing differs only
    assert options_agree(OPTS, other)
    assert not options_agree(OPTS, {**other, "D": "9"})
    assert not options_agree(OPTS, {})
    assert options_distinct(OPTS)
    assert not options_distinct({"A": "1", "B": "2", "C": "3", "D": "2."})
    assert options_distinct({"A": "x = 1", "B": "M(1; -2)", "C": "M(-2; -4)", "D": "x = -2"})
    assert options_agree({"A": "45^{\\circ}", "B": "60^{\\circ}", "C": "30°", "D": "26^{\\circ}33'"},
                         {"A": "45^0", "B": "60^0", "C": "30^0", "D": "26^033'"})


@pytest.mark.parametrize(
    "pred, truncated, expected",
    [
        ("C", False, ("correct", "choice", "C")),
        ("B. (4;5)", False, ("wrong", "choice", "B")),
        ("(2; 3)", False, ("correct", "option_value", "C")),  # the value itself
        ("8.0", False, ("wrong", "option_value", "D")),
        ("42", False, ("not_choice", None, None)),
        (None, True, ("truncated", None, None)),
        (None, False, ("no_answer", None, None)),
    ],
)
def test_outcome_mcq(pred, truncated, expected):
    item = _item(options=OPTS)
    assert item.gt_answer == "(2;3)" and item.gt_letter == "C"
    assert outcome(item, pred, truncated) == expected


def test_option_printed_twice_both_letters_are_right():
    opts = {"A": "x = -1", "B": "x = 1", "C": "x = 0", "D": "x = 0"}  # exam typo, key D
    item = _item(gt="D", options=opts)
    assert outcome(item, "C", False) == ("correct", "choice", "C")
    assert outcome(item, "x=0", False) == ("correct", "option_value", "D")
    assert outcome(item, "B", False)[0] == "wrong"


def test_options_drawn_as_figures_need_the_letter():
    item = _item(gt="D")  # no option texts
    assert outcome(item, "D", False) == ("correct", "choice", "D")
    assert outcome(item, "hình tứ diện", False) == ("not_choice", None, None)


def test_outcome_open_question():
    assert outcome(_item(gt="0.5", fmt="open"), r"\frac{1}{2}", False) == ("correct", "symbolic", None)
    assert outcome(_item(gt="2", fmt="open"), "3", False)[0] == "wrong"


def test_select_is_a_fixed_subset_in_file_order():
    items = [_item(i) for i in range(20)]
    a, b = select(items, 5), select(items, 5)
    assert a == b and len(a) == 5 and a == sorted(a, key=lambda x: int(x.id[1:]))
    assert select(items, None) == items


def test_check_config():
    s = Settings()
    check_config(CONFIGS["base_no_ocr"], s, None)
    with pytest.raises(ValueError, match="OCR"):
        check_config(CONFIGS["base_ocr"], s, None)
    with pytest.raises(ValueError, match="adapter"):
        check_config(CONFIGS["sft_no_ocr"], s, None)
    sft = Settings(vlm=VLMConfig(adapter="sft-v1"))
    check_config(CONFIGS["sft_no_ocr"], sft, None)
    assert run_name(CONFIGS["sft_no_ocr"], sft, "n40").endswith("_sft-v1_n40")


@pytest.fixture
def eval_dir(tmp_path):
    (tmp_path / "images").mkdir()
    items = [_item(i, gt=g) for i, g in enumerate("CCB")]
    for it in items:
        it.image_path(tmp_path).write_bytes(png_bytes())
    return tmp_path, items


async def test_run_eval_scores_writes_and_resumes(eval_dir, settings, tmp_path):
    root, items = eval_dir
    out = tmp_path / "results" / "run1"
    fake = FakeVLM(text="<problem>x</problem><think>t</think>\n1. ok\n\\boxed{C}")
    s = await run_eval(items, root, settings, CONFIGS["base_no_ocr"], out, client=fake.client(settings), progress=False)
    assert (s["n"], s["correct"], s["outcomes"]) == (3, 2, {"correct": 2, "wrong": 1})
    assert s["mcq_pred_letters"] == {"C": 3} and s["latency_ms"]["p50"] is not None
    assert len((out / "predictions.jsonl").read_text().splitlines()) == 3
    assert "Accuracy 2/3" in (out / "report.md").read_text()

    # resume: nothing is re-requested
    fake2 = FakeVLM()
    await run_eval(items, root, settings, CONFIGS["base_no_ocr"], out, client=fake2.client(settings), progress=False)
    assert fake2.requests == []

    assert "| run1 |" in ablation_table(tmp_path / "results")


async def test_failed_requests_are_retried_on_resume(eval_dir, settings, tmp_path):
    root, items = eval_dir
    out = tmp_path / "run"
    s = await run_eval(items, root, settings, CONFIGS["base_no_ocr"], out,
                       client=FakeVLM(status=400).client(settings), progress=False)
    assert s["outcomes"] == {"error": 3}
    fake = FakeVLM(text="<problem>x</problem><think>t</think>\n1. ok\n\\boxed{B}")
    s = await run_eval(items, root, settings, CONFIGS["base_no_ocr"], out, client=fake.client(settings), progress=False)
    assert len(fake.requests) == 3 and s["correct"] == 1
    recs = [json.loads(x) for x in (out / "predictions.jsonl").read_text().splitlines()]
    assert len(recs) == 3


async def test_boxed_values_and_rescore(eval_dir, settings, tmp_path):
    root, items = eval_dir  # gold C, C, B
    out = tmp_path / "run"
    fake = FakeVLM(text="<problem>x</problem><think>t</think>\n1. ok\n\\boxed{(2;3)}")  # value, not letter
    s = await run_eval(items, root, settings, CONFIGS["base_no_ocr"], out, client=fake.client(settings), progress=False)
    assert s["correct"] == 0 and s["outcomes"] == {"not_choice": 3}  # no options known yet

    # options added to the labels later: re-score the saved outputs, no generation
    with_opts = [it.model_copy(update={"options": OPTS, "gt_answer": OPTS[it.gt_letter]}) for it in items]
    s = rescore(out, with_opts)
    assert s["correct"] == 2
    assert s["option_value_mapped"] == {"n": 3, "correct": 2}
    rec = {r["id"]: r for r in map(json.loads, (out / "predictions.jsonl").read_text().splitlines())}["q2"]
    assert (rec["gt_answer"], rec["gt_letter"], rec["pred_choice"]) == ("(4;5)", "B", "C")  # labels refreshed
    assert s["prompt_version"] == "v7" and s["run"] == "run"  # settings of the original run kept
    assert "Accuracy 2/3" in (out / "report.md").read_text()


@pytest.mark.parametrize(
    "value, options, hits",
    [
        (r"\frac{9}{2}", {"A": r"I=\frac{9}{2}", "B": "8", "C": "1", "D": "2"}, ["A"]),  # "X =" prefix
        (r"2\sqrt{3}", {"A": "1", "B": r"2\sqrt{3}\left(cm\right)", "C": "3", "D": "4"}, ["B"]),  # unit
        (r"\frac{140}{3}", {"A": r"\frac{160}{3} cm^2", "B": r"\frac{140}{3} cm^2", "C": "1", "D": "2"}, ["B"]),
        # degrees: as math 90^{0} = 1, which must not match the option "1"
        ("90^{0}", {"A": "1", "B": "30°", "C": "45°", "D": r"90^{\circ}"}, ["D"]),
        ("x + m", {"A": "x", "B": "x + m", "C": "m", "D": "2"}, ["B"]),  # the parameter m is not a unit
    ],
)
def test_matching_ignores_units_prefixes_and_degree_marks(value, options, hits):
    from evaluation.options import matching_options
    assert matching_options(value, options) == hits
