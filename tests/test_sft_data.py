import pytest

from training.dedup import DedupIndex, is_duplicate, normalise, options_key
from training.sources import from_gsm8k_vi, from_math_vi, from_thptqg, repair_latex


def test_gsm8k_vi_keeps_answer_and_strips_wrapper():
    it = from_gsm8k_vi({"index": 7, "answer": "1,200", "problem": "Bài toán?",
                        "solution": "Solution:\nReason:\nBước 1.\nBước 2.\nAnswer:\n1200"}, "train")
    assert (it.id, it.answer, it.ref_solution) == ("gsm8kvi_train_7", "1200", "Bước 1.\nBước 2.")
    assert from_gsm8k_vi({"index": 1, "answer": "", "problem": "x"}, "train") is None


def test_gsm8k_vi_drops_problems_with_a_leaked_solution():
    row = {"index": 2, "answer": "3", "problem": "Có bao nhiêu quả táo?\n\nTa có 1 + 2 = 3.", "solution": ""}
    assert from_gsm8k_vi(row, "train") is None


def test_math_vi_answer_from_english_boxed():
    row = {"problem": "What is 1+1?", "problem_vi": "1+1 bằng mấy?", "level": "Level 1", "type": "Algebra",
           "solution": r"Clearly $1+1=\boxed{2}$.", "solution_vi": r"Rõ ràng $1+1=\boxed{2}$."}
    it = from_math_vi(row, "train", "algebra")
    assert it.answer == "2" and it.meta["subject"] == "algebra" and it.id.startswith("mathvi_algebra_train_")
    assert from_math_vi({**row, "solution": "no box"}, "train", "algebra") is None


def test_thptqg_math_only_and_value_answer():
    row = {"id": "abcdef0123456789", "domain": "math", "vi_problem": "Tìm $x$.", "answer": r"\boxed{\frac{1}{2}}",
           "vi_choices": None, "source": "THPT 2018 - MD 101"}
    it = from_thptqg(row)
    assert (it.answer, it.choices, it.id) == (r"\frac{1}{2}", None, "thptqg_abcdef012345")
    assert from_thptqg({**row, "domain": "physics"}) is None
    assert from_thptqg({**row, "vi_problem": None}) is None  # English-only rows are skipped


def test_thptqg_letter_answer_becomes_value():
    row = {"id": "x" * 16, "domain": "math", "vi_problem": "Chọn đáp án.", "answer": r"\boxed{B}",
           "vi_choices": ["A. 1", "B. 2", "C. 3", "D. 4"]}
    it = from_thptqg(row)
    assert (it.answer, it.answer_letter, it.choices["C"]) == ("2", "B", "3")


def test_normalise_ignores_latex_spelling_and_question_number():
    a = r"Câu 12: Cho hình chóp $S.ABCD$ có đáy là hình vuông cạnh $a$, $\dfrac{1}{2}$"
    b = r"Cho hình chóp S.ABCD có đáy là hình vuông cạnh \(a\), \frac{1}{2}"
    assert normalise(a) == normalise(b)


VIEXAM = {
    "q1#0": r"Cho hình chóp S.ABCD có đáy là hình vuông cạnh \(a\), mặt bên \(SAB\) là tam giác đều và nằm "
            r"trong mặt phẳng vuông góc với mặt phẳng đáy. Khoảng cách từ \(A\) đến mặt phẳng \((SCD)\) bằng",
    "q2#0": "Cho hàm số y = f(x) có bảng biến thiên như sau",
}


def test_same_question_is_duplicate_same_pattern_is_not():
    idx = DedupIndex(VIEXAM)
    same = idx.best("a", r"Cho hình chóp $S.ABCD$ có đáy là hình vuông cạnh $a$, mặt bên $SAB$ là tam giác đều và "
                         r"nằm trong mặt phẳng vuông góc với mặt phẳng đáy. Khoảng cách từ $A$ đến mặt phẳng $(SCD)$ bằng")
    assert same.ref_id == "q1#0" and is_duplicate(same)
    pattern = idx.best("b", r"Cho hình chóp $S.ABC$ có đáy là tam giác đều cạnh $4a$, $SA$ vuông góc với mặt phẳng "
                            r"đáy, góc giữa mặt phẳng $(SBC)$ và mặt đáy bằng $60^\circ$. Thể tích khối chóp bằng")
    assert not is_duplicate(pattern)


def test_short_generic_stem_alone_is_not_a_duplicate():
    m = DedupIndex(VIEXAM).best("c", "Cho hàm số $y=f(x)$ có bảng biến thiên như sau. Hàm số đạt cực đại tại")
    assert m.containment == 1.0 and not is_duplicate(m)  # the ViExam side is only a generic stem


def test_same_options_in_any_order_is_duplicate():
    idx = DedupIndex({"q#0": "đề bị chép sai hoàn toàn"}, {"q#0": {"A": "1", "B": "2", "C": "3", "D": "x^2"}})
    m = idx.best("d", "một đề khác hẳn", {"A": "x^{2}", "B": "3", "C": "1", "D": "2"})
    assert m.same_options and is_duplicate(m)
    assert options_key({"A": "1", "B": "1", "C": "2", "D": "3"}) is None  # repeated values: no fingerprint


@pytest.mark.parametrize("text", ["", "   "])
def test_empty_text_has_no_match(text):
    assert DedupIndex(VIEXAM).best("e", text) is None


def test_repair_latex_undoes_lost_and_doubled_escapes():
    assert repair_latex("$2\x08ig|z\x08ig|$, $\x0crac{7}{2}$, $\text{c}$") == r"$2\big|z\big|$, $\frac{7}{2}$, $\text{c}$"
    assert repair_latex("$60^\\\\circ$, tăng $6\\\\%$") == r"$60^\circ$, tăng $6\%$"
    assert repair_latex(r"$\begin{cases} x=1 \\ y=2 \end{cases}$") == r"$\begin{cases} x=1 \\ y=2 \end{cases}$"
    assert repair_latex("$\x1b[90m|w|$") is None
