"""Task 4.4 (option b): build the SFT targets from the reference solutions.

    uv run --group sft python scripts/build_targets.py            # train + val
    uv run --group sft python scripts/build_targets.py --show 20  # also print 20 random targets

Reads data/sft/{train,val}.jsonl and the rendered images (data/sft/images/renders.jsonl, Task 4.3).
Writes data/sft/targets/<split>.jsonl (id, source, image, answer, target, target_tokens) and
data/sft/targets/report.json (counts, why problems were dropped, target length in Qwen tokens).
dev has no reference solutions; it is scored on accuracy only.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from training.sources import SFTItem  # noqa: E402
from training.targets import build_target  # noqa: E402

SFT = ROOT / "data" / "sft"
MAX_TOKENS = 2048  # the generation limit at inference: a longer target cannot be produced
TOKENIZER = Path("/data/hf-cache/hub/models--Qwen--Qwen2.5-VL-3B-Instruct/snapshots")


def qwen_tokenizer():
    from tokenizers import Tokenizer

    files = sorted(TOKENIZER.glob("*/tokenizer.json"))
    if not files:
        sys.exit(f"no Qwen tokenizer under {TOKENIZER} (make download)")
    return Tokenizer.from_file(str(files[-1]))


def pct(xs: list[int], q: float) -> int:
    return sorted(xs)[min(int(q * len(xs)), len(xs) - 1)] if xs else 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument("--show", type=int, default=0, help="print this many random targets")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    tok = qwen_tokenizer()
    images_dir = SFT / "images"
    renders = {}
    if (images_dir / "renders.jsonl").exists():
        renders = {r["id"]: r for r in map(json.loads, (images_dir / "renders.jsonl").open())}
    out_dir = SFT / "targets"
    out_dir.mkdir(exist_ok=True)

    report: dict = {"tokenizer": "Qwen2.5-VL-3B-Instruct", "splits": {}}
    shown: list[dict] = []
    for split in args.splits:
        items = [SFTItem.model_validate_json(line) for line in (SFT / f"{split}.jsonl").open()]
        dropped: Counter = Counter()
        kept: list[dict] = []
        for it in items:
            if it.id not in renders:
                dropped["no image (Task 4.3 failure)"] += 1
                continue
            t = build_target(it)
            if t.text is None:
                dropped[t.reason] += 1
                continue
            n_tokens = len(tok.encode(t.text).ids)
            if n_tokens > MAX_TOKENS:
                dropped[f"target over {MAX_TOKENS} tokens"] += 1
                continue
            kept.append({"id": it.id, "source": it.source, "image": f"images/{renders[it.id]['file']}",
                         "answer": it.answer, "target": t.text, "target_tokens": n_tokens})
        with (out_dir / f"{split}.jsonl").open("w") as fh:
            for r in kept:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        lens = [r["target_tokens"] for r in kept]
        by_source = Counter(r["source"] for r in kept)
        report["splits"][split] = {
            "problems": len(items), "targets": len(kept), "by_source": dict(by_source),
            "dropped": dict(dropped.most_common()),
            "target_tokens": {"total": sum(lens), "mean": round(sum(lens) / max(len(lens), 1)),
                              "p50": pct(lens, .5), "p95": pct(lens, .95), "max": max(lens, default=0)},
        }
        shown += kept
        print(split, json.dumps(report["splits"][split], ensure_ascii=False))
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n")

    for r in random.Random(args.seed).sample(shown, min(args.show, len(shown))):
        print(f"\n===== {r['id']}  ({r['target_tokens']} tokens)  {r['image']}\n{r['target']}")


if __name__ == "__main__":
    main()
