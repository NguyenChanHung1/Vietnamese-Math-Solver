"""Read the options A-D of every multiple-choice eval question once and store them in labels.jsonl.

ViExam ships only the image and the correct letter, so the option texts are read from the image
with the VLM, twice at different resolutions. A question gets "options" only when both readings
find four options, agree on every one, and the four are distinct. The rest are listed in
data/eval/options_review.json for a manual look (fill "options" by hand to fix one, set
"gt_answer" to the correct option's text and add "options_from": "manual" to "meta").
Storing options also turns the answer into a value: gt_answer becomes the text of option gt_letter.

Needs the VLM server (make vlm). Re-running only reads questions that still have no options.

Usage: uv run python scripts/extract_options.py [--sides 1536,2048] [--concurrency 4] [--limit N]
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path

from core.config import get_settings
from evaluation.dataset import DEFAULT_LABELS, EvalItem
from evaluation.options import options_agree, options_distinct, read_options
from services.vlm_client import VLMClient


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=str(DEFAULT_LABELS))
    ap.add_argument("--sides", default="1536,2048", help="two image sizes for the two readings")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    labels = Path(args.labels)
    lines = [ln for ln in labels.read_text(encoding="utf-8").splitlines() if ln.strip()]
    items = [EvalItem.model_validate_json(ln) for ln in lines]
    todo = [x for x in items if x.format == "mcq" and not x.options
            and not x.meta.get("options_are_figures")][: args.limit]
    side_a, side_b = (int(s) for s in args.sides.split(","))

    client = VLMClient(get_settings().vlm)
    sem = asyncio.Semaphore(args.concurrency)
    review, n = [], 0

    async def one(item: EvalItem) -> None:
        nonlocal n
        data = item.image_path(labels.parent).read_bytes()
        async with sem:
            a, raw_a = await read_options(client, data, side_a)
            b, raw_b = await read_options(client, data, side_b)
        if options_agree(a, b) and options_distinct(a):
            item.options = a
            item.gt_answer = a[item.gt_letter]
            item.meta["options_from"] = "vlm_two_readings"
        else:
            reason = ("missing" if not a or not b else "disagree" if not options_agree(a, b) else "duplicate")
            review.append({"id": item.id, "reason": reason, f"read_{side_a}": raw_a, f"read_{side_b}": raw_b})
        n += 1
        print(f"\r{n}/{len(todo)} read, {len(review)} need review", end="", file=sys.stderr, flush=True)

    try:
        await asyncio.gather(*map(one, todo))
    finally:
        await client.aclose()
        print(file=sys.stderr)
        # Always save progress, even after Ctrl-C.
        labels.write_text("".join(x.model_dump_json() + "\n" for x in items), encoding="utf-8")
        (labels.parent / "options_review.json").write_text(json.dumps(review, ensure_ascii=False, indent=1) + "\n")

    have = sum(bool(x.options) for x in items if x.format == "mcq")
    total = sum(x.format == "mcq" for x in items)
    print(f"options stored for {have}/{total} MCQ questions; {len(review)} listed in options_review.json")


if __name__ == "__main__":
    asyncio.run(main())
