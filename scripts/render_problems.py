"""Task 4.3: render the SFT problems as exam-style images (LaTeX -> PDF -> PNG).

    uv run python scripts/render_problems.py                    # every split, skips images already made
    uv run python scripts/render_problems.py --sample 20        # 20 random problems, to look at
    uv run python scripts/render_problems.py --ids mathvi_...   # some problems

Writes data/sft/images/<split>/<id>.png and data/sft/images/renders.jsonl (one line per image: id, split,
file relative to the images folder, size, style). Problems that do not compile are listed in data/sft/images/failures.jsonl with the end
of the LaTeX/Asymptote log, and the run goes on. The style of an image depends only on --seed and the id.
Needs TeX Live (xelatex, fontspec, unicode-math), Asymptote and poppler (pdftoppm); CPU only.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from training.render import asy_blocks, asy_source, draw_style, style_record, tex_document  # noqa: E402
from training.sources import SFTItem  # noqa: E402

SFT = ROOT / "data" / "sft"
ASY_LIB = ROOT / "scripts" / "asy"  # olympiad.asy / cse5.asy stand-ins: AoPS loads them for every [asy]


def log_tail(path: Path, n: int = 12) -> str:
    if not path.exists():
        return ""
    lines = path.read_text(errors="replace").splitlines()
    errs = [i for i, l in enumerate(lines) if l.startswith("!") or "error" in l.lower()]
    start = errs[0] if errs else max(len(lines) - n, 0)
    return "\n".join(lines[start:start + n])


def run(cmd: list[str], cwd: Path, timeout: int) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, errors="replace", timeout=timeout, stdin=subprocess.DEVNULL,
                          env={**os.environ, "ASYMPTOTE_DIR": str(ASY_LIB)})


def render_one(item: SFTItem, split: str, out_dir: Path, seed: int) -> dict:
    style = draw_style(item.id, seed)
    with tempfile.TemporaryDirectory(prefix="render_") as tmp:
        work = Path(tmp)
        figures = []
        for i, code in enumerate(asy_blocks(item.problem)):
            (work / f"fig{i}.asy").write_text(asy_source(code, style))
            try:
                r = run(["asy", "-f", "pdf", "-tex", "xelatex", f"fig{i}.asy"], work, 120)
            except subprocess.TimeoutExpired:
                return {"id": item.id, "split": split, "stage": "asy", "error": "timeout"}
            if r.returncode or not (work / f"fig{i}.pdf").exists():
                return {"id": item.id, "split": split, "stage": "asy", "error": (r.stderr or r.stdout)[-1500:]}
            figures.append(f"fig{i}.pdf")
        (work / "p.tex").write_text(tex_document(item, style, figures))
        try:
            r = run(["xelatex", "-interaction=nonstopmode", "-halt-on-error", "p.tex"], work, 120)
        except subprocess.TimeoutExpired:
            return {"id": item.id, "split": split, "stage": "latex", "error": "timeout"}
        log = (work / "p.log").read_text(errors="replace") if (work / "p.log").exists() else ""
        if r.returncode or not (work / "p.pdf").exists():
            return {"id": item.id, "split": split, "stage": "latex", "error": log_tail(work / "p.log")}
        if "Missing character" in log:  # a glyph the font does not have would be silently left out
            missing = sorted({l for l in log.splitlines() if l.startswith("Missing character")})
            return {"id": item.id, "split": split, "stage": "font", "error": "\n".join(missing[:5])}
        r = run(["pdftoppm", "-r", str(style.dpi), "-png", "-singlefile", "p.pdf", "p"], work, 120)
        if r.returncode:
            return {"id": item.id, "split": split, "stage": "png", "error": r.stderr[-1500:]}
        dest = out_dir / split / f"{item.id}.png"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(work / "p.png", dest)
    w, h = Image.open(dest).size
    return {"id": item.id, "split": split, "file": f"{split}/{item.id}.png", "width": w, "height": h,
            "seed": seed, "style": style_record(style)}


def load(splits: list[str]) -> list[tuple[str, SFTItem]]:
    return [(s, SFTItem.model_validate_json(line)) for s in splits for line in (SFT / f"{s}.jsonl").open()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--splits", nargs="+", default=["train", "val", "dev"])
    ap.add_argument("--ids", nargs="+")
    ap.add_argument("--sample", type=int, help="render this many random problems (fixed by --seed)")
    ap.add_argument("--out", type=Path, default=SFT / "images")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max((os.cpu_count() or 2) - 2, 1))
    ap.add_argument("--force", action="store_true", help="render again images that already exist")
    args = ap.parse_args()

    items = load(args.splits)
    if args.ids:
        items = [x for x in items if x[1].id in set(args.ids)]
    if args.sample:
        items = random.Random(args.seed).sample(items, min(args.sample, len(items)))
    out: Path = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    renders_path, failures_path = out / "renders.jsonl", out / "failures.jsonl"

    # Keep the records of images not rendered in this run; this run's records replace the others.
    todo_ids = {it.id for _, it in items}
    renders = {r["id"]: r for r in map(json.loads, renders_path.open())} if renders_path.exists() else {}
    if not args.force:
        items = [(s, it) for s, it in items if not (it.id in renders and (out / renders[it.id]["file"]).exists())]
    failures = {r["id"]: r for r in map(json.loads, failures_path.open())} if failures_path.exists() else {}
    # Problems that left the splits since the last run (scripts/build_sft_data.py rebuilt them) go too.
    current = {it.id for _, it in load([s for s in ("train", "val", "dev") if (SFT / f"{s}.jsonl").exists()])}
    for gone in [i for i in renders if i not in current]:
        (out / renders.pop(gone)["file"]).unlink(missing_ok=True)
    for gone in [i for i in failures if i not in current]:
        failures.pop(gone)
    for i in {it.id for _, it in items}:
        failures.pop(i, None)

    print(f"{len(items)} to render ({len(todo_ids) - len(items)} already done), {args.workers} workers", flush=True)
    t0, done = time.time(), 0
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(render_one, it, s, out, args.seed) for s, it in items]
        for f in as_completed(futures):
            r = f.result()
            (renders if "file" in r else failures)[r["id"]] = r
            if "file" not in r:  # an image from an earlier run of a changed problem must not stay
                renders.pop(r["id"], None)
                (out / r["split"] / f"{r['id']}.png").unlink(missing_ok=True)
            done += 1
            if done % 500 == 0 or done == len(items):
                rate = done / (time.time() - t0)
                print(f"{done}/{len(items)}  {rate:.1f}/s  failures {sum(1 for _ in failures)}", flush=True)

    with renders_path.open("w") as fh:
        for r in sorted(renders.values(), key=lambda r: (r["split"], r["id"])):
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with failures_path.open("w") as fh:
        for r in sorted(failures.values(), key=lambda r: (r["split"], r["id"])):
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    stages: dict[str, int] = {}
    for r in failures.values():
        stages[r["stage"]] = stages.get(r["stage"], 0) + 1
    print(f"rendered {len(renders)} in total; failed {len(failures)} {stages} -> {failures_path}")


if __name__ == "__main__":
    main()
