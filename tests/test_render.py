from training.render import FONTS, asy_blocks, asy_source, draw_style, escape_text, problem_body, tex_document
from training.sources import SFTItem


def _item(problem: str, source: str = "math_vi") -> SFTItem:
    return SFTItem(id="x1", source=source, origin_split="train", problem=problem, answer="1")


def test_style_depends_only_on_seed_and_id():
    assert draw_style("a") == draw_style("a")
    assert draw_style("a") != draw_style("a", seed=1)
    styles = [draw_style(f"id{i}") for i in range(300)]
    assert {s.font for s in styles} == {f for f, _, _ in FONTS}
    assert all(11 <= s.width_cm <= 18 and 2 <= min(s.margins_mm) for s in styles)


def test_plain_text_is_escaped():
    assert escape_text("Giá $15, giảm 20% & #1_x {a}") == r"Giá \$15, giảm 20\% \& \#1\_x \{a\}"
    body = problem_body(_item("Tyler có $100 và 5% lãi", "gsm8k_vi"), [])
    assert body == r"Tyler có \$100 và 5\% lãi"


def test_latex_problems_keep_math_but_not_bare_percent_comments():
    body = problem_body(_item(r"Tính $\frac{1}{2}$ của 50% và $10\%$"), [])
    assert body == r"Tính $\frac{1}{2}$ của 50\% và $10\%$"


def test_asy_blocks_become_figures_in_place():
    p = "Đầu\n[asy]\ndraw((0,0)--(1,1));\n[/asy]\nGiữa [asy]size(3cm); dot((0,0));[/asy] Cuối"
    assert asy_blocks(p) == ["draw((0,0)--(1,1));", "size(3cm); dot((0,0));"]
    body = problem_body(_item(p), ["fig0.pdf", "fig1.pdf"])
    assert "[asy]" not in body and body.index("fig0.pdf") < body.index("Giữa") < body.index("fig1.pdf")


def test_asy_source_sets_a_size_only_when_missing():
    style = draw_style("a")
    assert "size(200);" in asy_source("draw((0,0)--(1,1));", style)
    assert "size(200);" not in asy_source("unitsize(1cm); draw((0,0)--(1,1));", style)
    assert style.font in asy_source("dot((0,0));", style)


def test_tex_document_has_label_and_fonts():
    style = draw_style("x1")
    doc = tex_document(_item("Tìm $x$."), style)
    assert doc.startswith(r"\documentclass") and doc.rstrip().endswith(r"\end{document}")
    assert style.font in doc and "Tìm $x$." in doc
    assert (style.label is None) or (style.label.split()[0] in doc)
