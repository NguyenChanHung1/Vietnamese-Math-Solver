from pathlib import Path

import pytest

from mathsolver.services.parser import extract_last_boxed, parse_solution

FIXTURES = Path(__file__).parent / "fixtures" / "raw_outputs"

WELL_FORMED = r"""<problem>
Cho tam giác $ABC$ vuông tại $A$, $AB = 4$ cm, $AC = 3$ cm. Tính $BC$.
</problem>
<think>
Tam giác vuông tại A nên BC là cạnh huyền. Dùng Pythagoras: 16 + 9 = 25.
</think>
1. Vì tam giác $ABC$ vuông tại $A$, theo định lý Pythagoras:
   $BC^2 = AB^2 + AC^2$.
2. Thay số: $BC^2 = 4^2 + 3^2 = 25$.
3. Vậy $BC = \sqrt{25} = 5$ cm.

Đáp án: \boxed{5}
"""


# ---------- extract_last_boxed ----------

@pytest.mark.parametrize(
    "text, expected",
    [
        (r"\boxed{5}", "5"),
        (r"a \boxed{1} then \boxed{2}", "2"),
        (r"\boxed{\frac{19}{12}}", r"\frac{19}{12}"),
        (r"\boxed{\left\{ x = 7, y = 3 \right\}}", r"\left\{ x = 7, y = 3 \right\}"),
        (r"\boxed {x=2, x=3}", "x=2, x=3"),
        (r"\fbox{42}", "42"),
        (r"\boxed{\sqrt{2}+\frac{1}{\sqrt{3}}}", r"\sqrt{2}+\frac{1}{\sqrt{3}}"),
        ("no answer here", None),
        (r"\boxed{\frac{1}{2", None),  # truncated -> unbalanced -> ignored
        (r"\boxed{3} ... \boxed{\frac{1}{", "3"),  # last complete box wins
    ],
)
def test_extract_last_boxed(text, expected):
    assert extract_last_boxed(text) == expected


# ---------- parse_solution ----------

def test_well_formed_output():
    p = parse_solution(WELL_FORMED)
    assert p.format_ok, p.issues
    assert p.problem.startswith("Cho tam giác")
    assert "Pythagoras" in p.think
    assert p.final_answer == "5"
    assert len(p.steps) == 3
    assert "BC^2 = AB^2 + AC^2" in p.steps[0]  # continuation line kept with its step
    assert all("Đáp án" not in s for s in p.steps)  # answer line is not a step


def test_truncated_think():
    p = parse_solution("<problem>2x+7=19</problem>\n<think>\nFirst subtract 7 so 2x = 12, then")
    assert p.think.startswith("First subtract")
    assert not p.answer_parsed
    assert not p.format_ok
    assert any("unclosed <think>" in i for i in p.issues)


def test_box_only_inside_think_is_used_but_flagged():
    p = parse_solution(r"<problem>p</problem><think>so \boxed{6}</think>")
    assert p.final_answer == "6"
    assert p.answer_parsed
    assert not p.format_ok
    assert any("outside the solution body" in i for i in p.issues)


def test_empty_box():
    p = parse_solution("<problem>p</problem><think>t</think>\n1. step\n\\boxed{}")
    assert not p.answer_parsed
    assert "empty \\boxed{}" in p.issues


def test_step_markers_variants():
    body = "<problem>p</problem><think>t</think>\nBước 1: a\nBước 2: b\n**3.** c\n\\boxed{1}"
    assert len(parse_solution(body).steps) == 3


def test_unnumbered_body_falls_back_to_paragraphs():
    p = parse_solution("<problem>p</problem><think>t</think>\nFirst para.\n\nSecond para.\n\n\\boxed{9}")
    assert p.steps == ["First para.", "Second para."]
    assert p.format_ok


@pytest.mark.parametrize("raw", ["", "   ", "garbage without anything"])
def test_garbage_never_raises(raw):
    p = parse_solution(raw)
    assert not p.format_ok
    assert p.final_answer is None


# ---------- real outputs from the base model (smoke test, no format prompt) ----------

@pytest.mark.parametrize(
    "name, answer",
    [("smoke_geo_01", "5"), ("smoke_print_03", "-2, 3"), ("smoke_print_08", "49")],
)
def test_real_base_model_outputs(name, answer):
    p = parse_solution((FIXTURES / f"{name}.txt").read_text())
    assert p.final_answer == answer  # answers extracted even though wrong ones are wrong
    assert p.answer_parsed
    assert not p.format_ok  # base prompt had no <problem>/<think> tags
    assert "missing <think>" in p.issues
    assert len(p.steps) >= 3
