import threading

import pytest

from services.answer_match import answers_match


@pytest.mark.parametrize(
    "pred, gold",
    [
        # symbolic equality
        (r"\frac{1}{2}", "0.5"),
        (r"2\sqrt{2}", r"\sqrt{8}"),
        ("x^2-1", "(x-1)(x+1)"),
        (r"\dfrac{19}{12}", r"\frac{19}{12}"),
        # sets of roots / systems (the two cases the loose matcher got wrong)
        ("2, 3", "x=2, x=3"),
        ("3, 2", "x=2, x=3"),
        ("7, 3", "x=7, y=3"),
        ("(7, 3)", "x=7, y=3"),
        # units and wrappers
        ("5 cm", "5"),
        (r"5 \text{ cm}", "5"),
        (r"78.5 \text{ cm}^2", "78.5"),
        # Vietnamese decimal comma
        ("2,5", "2.5"),
        ("-0,75", r"-\frac{3}{4}"),
        # intervals written the Vietnamese way
        ("(1;3)", "(1, 3)"),
        # rounding: prediction shows decimals and agrees to its own precision
        ("78.5", r"25\pi"),
        ("78.5", "78.54"),
        ("0.33", r"\frac{1}{3}"),
        ("3.14", r"\pi"),
        # multiple choice
        ("D", "D"),
        ("d", "D"),
        ("(B)", "B"),
        ("C.", "C"),
        (r"\text{A}", "A"),
        ("D. y = x^3 - 3x^2 + 1", "D"),
        ("Đáp án: B", "B"),
    ],
)
def test_equal_answers_match(pred, gold):
    r = answers_match(pred, gold)
    assert r.correct, (pred, gold, r)


@pytest.mark.parametrize(
    "pred, gold",
    [
        ("-2, 3", "x=2, x=3"),  # the base model's wrong roots from the smoke test
        ("49", "40"),  # the misread word problem
        ("2", "x=2, x=3"),  # only one of two roots
        ("2, 5", "2.5"),  # comma + space is a list, not a decimal
        ("3", "3.4"),  # integers get no rounding tolerance
        ("78", "78.5"),
        ("0.3", r"\frac{1}{3}"),  # 10% off
        ("99.9", "100"),  # rounds to 100 at 0 decimals? no: pred has 1 decimal -> 99.9 != 100.0
        (r"-\infty", "4"),
        (r"\frac{8}{3}", "8"),
        ("A", "D"),
        ("B. 462", "C"),
        ("Không có đáp án", "C"),  # free text never matches a letter
        ("", "5"),
        (None, "5"),
        ("5", ""),
    ],
)
def test_different_answers_do_not_match(pred, gold):
    r = answers_match(pred, gold)
    assert not r.correct, (pred, gold, r)


def test_method_reported():
    assert answers_match("D", "D").method == "choice"
    assert answers_match(r"\frac{1}{2}", "0.5").method == "symbolic"
    assert answers_match("78.5", r"25\pi").method == "rounding"
    assert answers_match("", "1").method == "none"


def test_works_outside_main_thread():
    # math-verify's SIGALRM timeout only works in the main thread (GRPO workers, thread pools).
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("r", answers_match("2, 3", "x=2, x=3")))
    t.start()
    t.join()
    assert out["r"].correct


@pytest.mark.parametrize(
    "pred, gold, expected",
    [
        (r"462\pi (cm^3)", r"462\pi", True),
        ("60°", "60", True),
        ("3 m", "3", True),
        ("x+m", "x", False),  # parameter m (very common in Vietnamese problems) is not "metre"
        ("x+m", "x+m", True),
        ("m=2", "2", True),
        ("2x", "2", False),  # only known units are stripped
    ],
)
def test_units_only_after_numbers(pred, gold, expected):
    assert answers_match(pred, gold).correct is expected
