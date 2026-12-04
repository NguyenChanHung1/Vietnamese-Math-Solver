"""Solve one or more images from the command line and print SolveResult JSON.

Usage:
  uv run python -m mathsolver.cli data/samples/geo_01.png [more.png ...] [--no-ocr] [--brief]
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from mathsolver.core.config import get_settings
from mathsolver.services.solver import SolverPipeline
from mathsolver.services.preprocess import ImageDecodeError
from mathsolver.services.vlm_client import VLMClient, VLMError


def _brief(path: str, r) -> str:
    steps = "\n".join(f"  {s}" for s in r.steps)
    return (f"== {path}  [{r.request_id}]\nĐề: {r.problem}\n{steps}\n"
            f"Đáp án: {r.final_answer}  (format_ok={r.format_ok}, {r.usage.completion_tokens} tok, "
            f"{r.timing.total_ms / 1000:.1f}s){'  issues=' + str(r.issues) if r.issues else ''}")


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+")
    ap.add_argument("--no-ocr", action="store_true", help="skip OCR even if an engine is configured")
    ap.add_argument("--brief", action="store_true", help="human-readable summary instead of JSON")
    args = ap.parse_args()

    settings = get_settings()
    client = VLMClient(settings.vlm)
    pipeline = SolverPipeline(settings, client, ocr=None)  # OCR engines arrive with task 1.3
    status = 0
    try:
        for path in args.images:
            try:
                r = await pipeline.solve(Path(path).read_bytes(), use_ocr=not args.no_ocr)
            except (OSError, ImageDecodeError, VLMError) as e:
                print(f"{path}: {type(e).__name__}: {e}", file=sys.stderr)
                status = 1
                continue
            print(_brief(path, r) if args.brief else r.model_dump_json(indent=2))
    finally:
        await client.aclose()
    return status


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
