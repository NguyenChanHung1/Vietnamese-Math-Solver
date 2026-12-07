import json

import pytest

from evaluation.dataset import EvalItem
from evaluation.judge import Verdict, load_verdicts, prepare, summarize, write_summary

OK = dict(transcription="faithful", reasoning="valid", answer_supported=True, answer_equivalent=True)
BAD = dict(transcription="major", reasoning="flawed", first_error="problem", error_type="misread",
           answer_supported=True, answer_equivalent=True, note="chép sai bảng")


def _run(tmp_path, outcomes, verdicts):
    run = tmp_path / "run"
    (run / "judge").mkdir(parents=True)
    recs = [{"id": f"q{i}", "outcome": o, "gt_answer": "1", "pred": "1"} for i, o in enumerate(outcomes)]
    (run / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    (run / "judge" / "verdict_00.jsonl").write_text(
        "".join(json.dumps({"id": f"q{i}", **v}, ensure_ascii=False) + "\n" for i, v in enumerate(verdicts)))
    return run


def test_error_type_exactly_when_not_valid():
    Verdict(id="a", **OK)
    Verdict(id="a", **BAD)
    with pytest.raises(ValueError, match="error_type"):
        Verdict(id="a", **{**OK, "error_type": "logic"})
    with pytest.raises(ValueError, match="error_type"):
        Verdict(id="a", **{**BAD, "error_type": None})


def test_lucky_answers_are_not_verified(tmp_path):
    wrong = {**BAD, "answer_equivalent": False, "transcription": "faithful", "error_type": "calculation"}
    run = _run(tmp_path, ["correct", "correct", "wrong", "correct"],
               [OK, BAD, wrong, {**OK, "answer_supported": False}])
    s = summarize(run)
    assert s["accuracy"] == 0.75 and s["reasoning_verified_accuracy"] == 0.25
    assert s["lucky_among_correct"] == {"n": 2, "share": round(2 / 3, 4)}
    assert s["error_type_on_lucky"] == {"misread": 1, "unsupported": 1}
    assert s["error_type_on_wrong_answers"] == {"calculation": 1}
    assert s["scorer_disagreements"] == []
    write_summary(run)
    assert "reasoning-verified accuracy** | **25.0%" in (run / "judge" / "report.md").read_text()


def test_scorer_disagreement_and_duplicates(tmp_path):
    run = _run(tmp_path, ["not_choice"], [{**OK}])  # judge: answer is right, scorer missed it
    assert [d["id"] for d in summarize(run)["scorer_disagreements"]] == ["q0"]
    (run / "judge" / "verdict_01.jsonl").write_text(json.dumps({"id": "q0", **OK}) + "\n")
    with pytest.raises(ValueError, match="judged twice"):
        load_verdicts(run)


def test_prepare_shards(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    recs = [{"id": f"q{i}", "outcome": "error" if i == 0 else "wrong", "raw_output": "x"} for i in range(5)]
    (run / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    items = [EvalItem(id=f"q{i}", image=f"images/q{i}.png", source="viexam", format="mcq", gt_letter="A",
                      gt_answer="A") for i in range(5)]
    paths = prepare(run, items, tmp_path, shards=2)
    lines = [json.loads(x) for p in paths for x in p.read_text().splitlines()]
    assert sorted(x["id"] for x in lines) == ["q1", "q2", "q3", "q4"]  # failed requests skipped
    assert lines[0]["image"].endswith("images/q1.png") and lines[0]["gt_letter"] == "A"


def test_lines_in_another_shards_file_are_skipped(tmp_path):
    run = _run(tmp_path, ["correct", "wrong"], [OK, BAD])
    (run / "judge" / "input_00.jsonl").write_text(json.dumps({"id": "q0"}) + "\n")
    (run / "judge" / "input_01.jsonl").write_text(json.dumps({"id": "q1"}) + "\n")
    (run / "judge" / "verdict_01.jsonl").write_text(json.dumps({"id": "q1", **BAD}) + "\n")
    misplaced = []
    vs = load_verdicts(run, misplaced)
    assert sorted(vs) == ["q0", "q1"] and misplaced == ["verdict_00.jsonl:q1"]
