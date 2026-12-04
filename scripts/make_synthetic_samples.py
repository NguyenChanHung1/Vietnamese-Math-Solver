"""Phase 0.3: render a small set of *printed* math problems for smoke tests.

Real photos (handwritten, camera shots) must be added by hand to data/samples/
and registered in data/samples/answers.json with "source": "real".

Usage: uv run python scripts/make_synthetic_samples.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "data" / "samples"

# id, type, lines of the problem (mathtext allowed), ground-truth answer (LaTeX)
PROBLEMS = [
    ("print_01", "print", ["Giải phương trình:", r"$2x + 7 = 19$"], "6"),
    ("print_02", "print", ["Tính giá trị biểu thức:", r"$\frac{3}{4} + \frac{5}{6}$"], r"\frac{19}{12}"),
    ("print_03", "print", ["Giải phương trình:", r"$x^2 - 5x + 6 = 0$"], "x=2, x=3"),
    ("print_04", "print", ["Tính:", r"$\sqrt{144} + 3^{3}$"], "39"),
    ("print_05", "print", ["Tính tích phân:", r"$\int_{0}^{2} 3x^{2}\,dx$"], "8"),
    ("print_06", "print", ["Giải hệ phương trình:", r"$x + y = 10$", r"$x - y = 4$"], "x=7, y=3"),
    ("print_07", "print", ["Tìm giới hạn:", r"$\lim_{x \to 2} \frac{x^{2}-4}{x-2}$"], "4"),
    ("print_08", "print",
     ["Một cửa hàng bán 120 quyển sách trong 3 ngày.",
      "Ngày đầu bán 35 quyển, ngày thứ hai bán nhiều hơn",
      "ngày đầu 10 quyển. Hỏi ngày thứ ba bán bao nhiêu quyển?"], "40"),
]


def render_text(pid: str, lines: list[str]) -> None:
    fig = plt.figure(figsize=(7, 0.7 + 0.75 * len(lines)), dpi=150)
    for i, line in enumerate(lines):
        fig.text(0.05, 1 - (i + 0.8) / (len(lines) + 0.4), line, fontsize=18, va="center")
    fig.savefig(OUT / f"{pid}.png", facecolor="white", bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)


def render_right_triangle() -> None:
    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    pts = [(0, 0), (4, 0), (0, 3)]
    ax.add_patch(Polygon(pts, fill=False, lw=2))
    ax.plot([0, 0.3, 0.3], [0.3, 0.3, 0], "k-", lw=1)  # right-angle marker
    for (x, y), name in zip(pts, ["A", "B", "C"]):
        ax.annotate(name, (x, y), textcoords="offset points", xytext=(-14 if x == 0 else 6, -14 if y == 0 else 4),
                    fontsize=16)
    ax.text(2, -0.4, "4 cm", ha="center", fontsize=14)
    ax.text(-0.6, 1.5, "3 cm", va="center", fontsize=14)
    ax.set_xlim(-1.2, 5); ax.set_ylim(-1.6, 3.8); ax.set_aspect("equal"); ax.axis("off")
    fig.text(0.05, 0.08, r"Cho tam giác ABC vuông tại A. Tính độ dài cạnh BC.", fontsize=15)
    fig.savefig(OUT / "geo_01.png", facecolor="white")
    plt.close(fig)


def render_circle() -> None:
    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    ax.add_patch(plt.Circle((0, 0), 2, fill=False, lw=2))
    ax.plot([0, 2], [0, 0], "k-", lw=1.5)
    ax.plot(0, 0, "ko")
    ax.text(-0.25, -0.35, "O", fontsize=16)
    ax.text(1, 0.15, "r = 5 cm", ha="center", fontsize=14)
    ax.set_xlim(-3, 3); ax.set_ylim(-2.9, 2.5); ax.set_aspect("equal"); ax.axis("off")
    fig.text(0.05, 0.06, r"Tính diện tích hình tròn tâm O (lấy $\pi \approx 3.14$).", fontsize=15)
    fig.savefig(OUT / "geo_02.png", facecolor="white")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    labels = []
    for pid, typ, lines, ans in PROBLEMS:
        render_text(pid, lines)
        labels.append({"id": pid, "file": f"{pid}.png", "type": typ, "source": "synthetic", "gt_answer": ans})
    render_right_triangle()
    labels.append({"id": "geo_01", "file": "geo_01.png", "type": "geometry", "source": "synthetic", "gt_answer": "5"})
    render_circle()
    labels.append({"id": "geo_02", "file": "geo_02.png", "type": "geometry", "source": "synthetic", "gt_answer": "78.5"})

    path = OUT / "answers.json"
    existing = json.loads(path.read_text()) if path.exists() else []
    keep = [e for e in existing if e.get("source") != "synthetic"]  # preserve hand-added real samples
    path.write_text(json.dumps(keep + labels, ensure_ascii=False, indent=2))
    print(f"Wrote {len(labels)} synthetic samples (+{len(keep)} real kept) to {OUT}")


if __name__ == "__main__":
    main()
