"""Task 4.3: turn a text problem into an exam-style LaTeX page (rendered to PNG by scripts/render_problems.py).

The look of every page is drawn from a generator seeded with (seed, item id), so a re-run gives the same
image: text and math font, size, line spacing, text width, the "Câu N:" label, colours, margins and DPI.
GSM8K problems are plain text and are escaped; MATH and national-exam problems are LaTeX already.
`[asy]` figures are cut out and rendered by Asymptote, then included where they were in the text.
"""
from __future__ import annotations

import random
import re
from dataclasses import asdict, dataclass

from training.sources import SFTItem

# (text font, math font, weight): Times New Roman first, as in most Vietnamese exam papers.
FONTS: list[tuple[str, str, int]] = [
    ("Times New Roman", "texgyretermes-math.otf", 40),
    ("TeX Gyre Termes", "texgyretermes-math.otf", 10),
    ("Latin Modern Roman", "latinmodern-math.otf", 14),
    ("Tinos", "STIXTwoMath-Regular.otf", 8),
    ("Noto Serif", "STIXTwoMath-Regular.otf", 8),
    ("DejaVu Serif", "DejaVuMathTeXGyre.ttf", 6),
    ("TeX Gyre Pagella", "texgyrepagella-math.otf", 6),
    ("Arial", "STIXTwoMath-Regular.otf", 8),
]
LABELS = ["Câu {n}:", "Câu {n}.", "Câu {n}:", "Bài {n}:", "Bài {n}.", "Ví dụ {n}."]
LABEL_COLOURS = ["black", "black", "black", "blue!70!black", "red!60!black", "blue!40!black"]

_ASY = re.compile(r"\[asy\](.*?)\[/asy\]", re.S)
_TEXT_SPECIALS = {"\\": r"\textbackslash{}", "$": r"\$", "%": r"\%", "&": r"\&", "#": r"\#", "_": r"\_",
                  "^": r"\^{}", "~": r"\~{}", "{": r"\{", "}": r"\}"}
_LONE_PERCENT = re.compile(r"(?<!\\)%")


@dataclass(frozen=True)
class Style:
    font: str
    math_font: str
    size_pt: float
    leading: float  # baselineskip / font size
    width_cm: float  # maximum text width; short problems are narrower
    label: str | None  # "Câu 12:" or None
    label_colour: str
    text_colour: str
    background: str
    margins_mm: tuple[float, float, float, float]  # left, bottom, right, top
    dpi: int


def draw_style(item_id: str, seed: int = 0) -> Style:
    rng = random.Random(f"{seed}:{item_id}")
    font, math_font, _ = rng.choices(FONTS, weights=[w for *_, w in FONTS])[0]
    size = rng.choice([11, 12, 12, 13, 13, 14])
    width = round(rng.uniform(11, 18), 1)
    label = None if rng.random() < 0.2 else rng.choice(LABELS).format(n=rng.randint(1, 50))
    # pixels across a full-width line: 800-1500, roughly a phone photo of one question
    dpi = int(rng.uniform(800, 1500) / (width / 2.54))
    return Style(
        font=font, math_font=math_font, size_pt=size, leading=round(rng.uniform(1.2, 1.5), 2), width_cm=width,
        label=label, label_colour=rng.choice(LABEL_COLOURS),
        text_colour="black" if rng.random() < 0.85 else "black!85",
        background="white" if rng.random() < 0.85 else rng.choice(["yellow!4", "orange!5", "black!3"]),
        margins_mm=tuple(round(rng.uniform(2, 10), 1) for _ in range(4)),
        dpi=dpi,
    )


def escape_text(s: str) -> str:
    """Plain text (GSM8K) to LaTeX: every special character is printed as itself."""
    return "".join(_TEXT_SPECIALS.get(c, c) for c in s)


def asy_blocks(problem: str) -> list[str]:
    return [m.strip() for m in _ASY.findall(problem)]


# AoPS loads graph/olympiad/cse5/math for every [asy] (scripts/asy holds stand-ins for the last two); labels
# are typeset with the page's fonts (some are Vietnamese); 3D figures are drawn as vectors (no display here).
ASY_HEAD = """import graph;
import olympiad;
import cse5;
import math;
settings.outformat = "pdf";
settings.render = 0;
settings.prc = false;
texpreamble("\\usepackage{fontspec}\\usepackage{unicode-math}\\setmainfont{%(font)s}\\setmathfont{%(math_font)s}");
defaultpen(fontsize(10pt));
"""
_ASY_SIZE = re.compile(r"\b(?:unit)?size\s*\(")


def asy_source(code: str, style: Style) -> str:
    """A complete Asymptote file for one [asy] block. Without a size() call one unit is 1bp and a figure
    drawn on a 10x10 grid would be 4mm wide, so those get size(200)."""
    size = "" if _ASY_SIZE.search(code) else "size(200);\n"
    return ASY_HEAD % {"font": style.font, "math_font": style.math_font} + size + code + "\n"


def problem_body(item: SFTItem, figures: list[str]) -> str:
    """The problem as LaTeX. figures[i] is the PDF file of the i-th [asy] block."""
    if item.source == "gsm8k_vi":
        return escape_text(item.problem.strip())
    parts = _ASY.split(item.problem.strip())  # text, asy, text, asy, ...
    out = []
    for i, part in enumerate(parts):
        if i % 2:
            out.append("\n\n\\begin{center}\\includegraphics[max width=\\linewidth,max height=9cm]{%s}"
                       "\\end{center}\n\n" % figures[i // 2])
        else:
            # A bare % in a translation would start a comment and swallow the rest of the line.
            out.append(_LONE_PERCENT.sub(r"\\%", part))
    return "".join(out).strip()


PREAMBLE = r"""\documentclass[varwidth=%(width)scm,border={%(margins)s}]{standalone}
\usepackage{amsmath,amssymb,mathtools}
\usepackage{unicode-math}
\setmainfont{%(font)s}
\setmathfont{%(math_font)s}
\usepackage[table]{xcolor}
\usepackage{graphicx}
\usepackage[export]{adjustbox}
\usepackage{array}
\providecommand{\bold}[1]{\mathbf{#1}}
\providecommand{\textdollar}{\$}
\frenchspacing
\setlength{\parindent}{0pt}
\setlength{\parskip}{0.4em}
\pagecolor{%(background)s}
\begin{document}
\fontsize{%(size)s}{%(skip)s}\selectfont\color{%(text_colour)s}%%
"""


def tex_document(item: SFTItem, style: Style, figures: list[str] | None = None) -> str:
    head = PREAMBLE % {
        "width": style.width_cm, "margins": " ".join(f"{m}mm" for m in style.margins_mm), "font": style.font,
        "math_font": style.math_font, "background": style.background, "size": f"{style.size_pt}pt",
        "skip": f"{round(style.size_pt * style.leading, 1)}pt", "text_colour": style.text_colour,
    }
    label = f"\\textbf{{\\color{{{style.label_colour}}}{escape_text(style.label)}}} " if style.label else ""
    return f"{head}{label}{problem_body(item, figures or [])}\n\\end{{document}}\n"


def style_record(style: Style) -> dict:
    return asdict(style)
