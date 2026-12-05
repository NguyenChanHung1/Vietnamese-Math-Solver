"""python -m evaluation --config base_no_ocr [--limit 50] [--max-side 1536] [--tag x] [--source viexam]
   python -m evaluation --rescore [RUN ...]   re-score saved runs (after scoring/label changes), no GPU

Results go to results/<config>_<prompt>_ms<max_side>[_adapter][_tag]/; re-running the same
command resumes. results/ablation.md is regenerated after every run.
"""
import argparse
import asyncio
from pathlib import Path

from core.config import get_settings
from evaluation.dataset import DEFAULT_LABELS, load_eval_set
from evaluation.runner import CONFIGS, RESULTS_DIR, ablation_table, rescore, run_eval, run_name, select


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m evaluation")
    ap.add_argument("--config", choices=sorted(CONFIGS), default="base_no_ocr")
    ap.add_argument("--labels", default=str(DEFAULT_LABELS))
    ap.add_argument("--source", action="append", help="only these sources (repeatable)")
    ap.add_argument("--limit", type=int, help="fixed random subset of N questions (seed 0)")
    ap.add_argument("--max-side", type=int, help="override preprocess.max_side")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--tag", help="suffix for the run directory")
    ap.add_argument("--rescore", nargs="*", metavar="RUN",
                    help="re-score finished runs from saved outputs, no GPU (no RUN: all in results/)")
    args = ap.parse_args()

    if args.rescore is not None:
        items = load_eval_set(Path(args.labels), require_images=False)
        runs = [RESULTS_DIR / r for r in args.rescore] or sorted(p.parent for p in RESULTS_DIR.glob("*/summary.json"))
        for run in runs:
            s = rescore(run, items)
            print(f"{run.name}: solved {s['accuracy']:.1%}, strict {s['strict_accuracy']:.1%} ({s['n']} questions)")
        (RESULTS_DIR / "ablation.md").write_text(ablation_table())
        return

    settings = get_settings()
    if args.max_side:
        settings = settings.model_copy(update={"preprocess": settings.preprocess.model_copy(
            update={"max_side": args.max_side})})
    cfg = CONFIGS[args.config]
    labels = Path(args.labels)
    items = select(load_eval_set(labels, sources=set(args.source) if args.source else None), args.limit)
    name = run_name(cfg, settings, args.tag or (f"n{args.limit}" if args.limit else None))
    out = RESULTS_DIR / name
    print(f"{name}: {len(items)} questions -> {out}")

    s = asyncio.run(run_eval(items, labels.parent, settings, cfg, out, concurrency=args.concurrency))
    (RESULTS_DIR / "ablation.md").write_text(ablation_table())
    print(f"solved {s['correct']}/{s['n']} = {s['accuracy']:.1%} | strict {s['strict_accuracy']:.1%} | "
          f"outcomes {s['outcomes']} | "
          f"latency p50/p95 ms {s['latency_ms']}")
    print(f"MCQ letters predicted {s['mcq_pred_letters']} vs gold {s['mcq_gold_letters']}")
    print(f"report: {out / 'report.md'}")


if __name__ == "__main__":
    main()
