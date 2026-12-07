from services.parser import parse_solution
from training.sources import SFTItem
from training.targets import FIGURE, build_target, group_steps, max_repeats, sentences


def _item(problem: str, sol: str, answer: str, source: str = "math_vi") -> SFTItem:
    return SFTItem(id="x", source=source, origin_split="train", problem=problem, answer=answer, ref_solution=sol)


def test_gsm8k_target_has_steps_escaped_money_and_the_verified_box():
    t = build_target(_item("Tyler có $100. Còn lại bao nhiêu?", "Kéo giá 8 x $5 = $40. Còn 100 - 40 = $60.",
                           "60", "gsm8k_vi"))
    p = parse_solution(t.text)
    assert p.format_ok and p.final_answer == "60" and p.think == ""
    assert p.problem == r"Tyler có \$100. Còn lại bao nhiêu?"
    assert p.steps == [r"1. Kéo giá 8 x \$5 = \$40.", r"2. Còn 100 - 40 = \$60."]


def test_math_target_unboxes_the_steps_and_replaces_figures():
    t = build_target(_item("Tính $x$.\n[asy]draw((0,0)--(1,1));[/asy]", r"Ta có $x = 2$, nên $x^2=\boxed{4}$.", "4"))
    assert t.text.count(r"\boxed") == 1 and t.text.rstrip().endswith(r"\boxed{4}")
    assert FIGURE in parse_solution(t.text).problem and "[asy]" not in t.text


def test_untrustworthy_reference_solutions_are_dropped():
    assert build_target(_item("p", r"$\boxed{5}$", "4")).reason == "reference answer differs from the verified one"
    assert build_target(_item("p", r"根 $\boxed{4}$", "4")).reason == "chinese characters"
    assert build_target(_item("p", r"Câu đó dịch sang tiếng Việt là $\boxed{4}$", "4")).reason.startswith("translator")
    loop = "Số lượng gà trên trang trại sau khi bán đi một nửa vẫn còn lại là 200 con. " * 10
    assert build_target(_item("p", loop, "200", "gsm8k_vi")).reason == "translation loops"
    assert build_target(_item("p", "", "4")).reason == "no reference solution"


def test_sentences_never_split_inside_math():
    para = r"Ta có $a. B$ và $$x=1. Y$$Do đó \begin{align*} a&=1. C \end{align*} xong. Vậy $x=1$."
    assert sentences(para) == [r"Ta có $a. B$ và $$x=1. Y$$Do đó \begin{align*} a&=1. C \end{align*} xong.",
                               "Vậy $x=1$."]
    assert sentences(r"Giá \$5. Còn \$3.") == [r"Giá \$5.", r"Còn \$3."]


def test_short_sentences_are_grouped_into_steps():
    assert group_steps(["Một.", "Hai.", "x" * 160, "Ba."]) == ["Một. Hai. " + "x" * 160 + " Ba."]
    assert group_steps(["a" * 160, "b" * 160]) == ["a" * 160, "b" * 160]


def test_max_repeats_counts_non_overlapping_copies():
    assert max_repeats("ab" * 100, window=10) == 20
    assert max_repeats("abcdefghij" * 3, window=10) == 3
    assert max_repeats("short", window=10) == 0
