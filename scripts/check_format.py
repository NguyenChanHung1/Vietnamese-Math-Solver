"""Task 1.4 acceptance: run the prompt on data/samples and report format compliance.

Prints per-sample: format_ok, issues, extracted answer vs ground truth (loose string match;
the sympy matcher comes in task 3.2), language guess and latency. Saves raw outputs to
outputs/format_check/<prompt_version>/ for later inspection.

Usage: uv run python scripts/check_format.py [--samples data/samples] [--only geo_01,print_03]
"""
import argparse
import asyncio
import json
import re
from pathlib import Path

from mathsolver.core.config import get_settings
from mathsolver.services.parser import parse_solution
from mathsolver.services.preprocess import prepare_image
from mathsolver.services.prompts import PROMPT_VERSION, build_messages
from mathsolver.services.vlm_client import VLMClient

ROOT = Path(__file__).resolve().parents[1]
VI_CHARS = re.compile(r"[ăâđêôơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ]", re.IGNORECASE)


def loose(ans: str | None) -> str:
    if ans is None:
        return ""
    a = re.sub(r"\\(text|mathrm)\{[^}]*\}|\\[,;! ]|\s|\$|cm|\\left|\\right", "", ans)
    return a.replace("\\dfrac", "\\frac").replace("{,}", ".").rstrip(".").lower()


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", default=str(ROOT / "data" / "samples"))
    ap.add_argument("--only", default="")
    args = ap.parse_args()

    settings = get_settings()
    client = VLMClient(settings.vlm)
    samples_dir = Path(args.samples)
    labels = json.loads((samples_dir / "answers.json").read_text())
    if args.only:
        keep = set(args.only.split(","))
        labels = [x for x in labels if x["id"] in keep]

    out_dir = ROOT / "outputs" / "format_check" / PROMPT_VERSION
    out_dir.mkdir(parents=True, exist_ok=True)

    n_fmt = n_ans = n_correct = n_vi = 0
    for item in labels:
        img = prepare_image((samples_dir / item["file"]).read_bytes(), settings.preprocess.max_side)
        r = await client.generate(build_messages(img.data_url))
        (out_dir / f"{item['id']}.txt").write_text(r.text)
        p = parse_solution(r.text)
        correct = loose(p.final_answer) == loose(item["gt_answer"])
        vi = bool(VI_CHARS.search(" ".join(p.steps)))
        n_fmt += p.format_ok
        n_ans += p.answer_parsed
        n_correct += correct
        n_vi += vi
        print(f"{item['id']:10} fmt={'OK ' if p.format_ok else 'BAD'} ans={p.final_answer!r:18} "
              f"gt={item['gt_answer']!r:12} {'✓' if correct else '✗'} vi={'Y' if vi else 'N'} "
              f"{r.completion_tokens:4d}tok {r.latency_ms / 1000:5.1f}s {'TRUNC' if r.truncated else ''}"
              f"{' issues=' + str(p.issues) if p.issues else ''}")
    n = len(labels)
    print(f"\nprompt {PROMPT_VERSION}: format_ok {n_fmt}/{n} ({n_fmt / n:.0%}) | answer parsed {n_ans}/{n} | "
          f"loose-correct {n_correct}/{n} | Vietnamese steps {n_vi}/{n}")
    print(f"raw outputs: {out_dir}")
    await client.aclose()


if __name__ == "__main__":
    asyncio.run(main())
