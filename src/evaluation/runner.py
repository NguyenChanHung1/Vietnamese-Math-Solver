"""Task 3.3: run the solver over the eval set and score it.

Every prediction is appended to results/<run>/predictions.jsonl as soon as it finishes, so a
long run can be interrupted and resumed (already-scored ids are skipped). summary.json and
report.md are rewritten at the end; results/ablation.md compares all runs.

Two accuracies for multiple choice (evaluation.options):
  strict   the model boxed the correct letter
  solved   strict, or the boxed value equals exactly one option and it is the correct one
           ("accuracy" in summaries is solved; open questions count the same in both)

Outcome of one question (exactly one):
  correct      answer matches the reference (services.answer_match / the option letter)
  wrong        an answer was given and it is wrong
  not_choice   multiple choice, but the boxed answer names no option letter and its value
               matches none of the options (dataset options, else the model's transcription)
  no_answer    no \\boxed{} answer could be parsed
  truncated    hit max_tokens before answering (usually a reasoning loop)
  error        the VLM request failed
"""
from __future__ import annotations

import asyncio
import json
import random
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.config import PROJECT_ROOT, Settings
from evaluation.dataset import EvalItem
from evaluation.options import extract_options, option_for_value
from services.answer_match import answers_match, choice_letter
from services.prompts import PROMPT_VERSION
from services.solver import OCREngine, SolverPipeline
from services.vlm_client import VLMClient, VLMError

RESULTS_DIR = PROJECT_ROOT / "results"


@dataclass(frozen=True)
class EvalConfig:
    """One row of the ablation table."""

    name: str
    use_ocr: bool
    sft: bool  # needs settings.vlm.adapter


CONFIGS = {
    "base_no_ocr": EvalConfig("base_no_ocr", use_ocr=False, sft=False),
    "base_ocr": EvalConfig("base_ocr", use_ocr=True, sft=False),
    "sft_no_ocr": EvalConfig("sft_no_ocr", use_ocr=False, sft=True),
    "sft_ocr": EvalConfig("sft_ocr", use_ocr=True, sft=True),
}


def check_config(cfg: EvalConfig, settings: Settings, ocr: OCREngine | None) -> None:
    if cfg.use_ocr and ocr is None:
        raise ValueError(f"{cfg.name} needs an OCR engine (ocr.engine is {settings.ocr.engine!r}; task 1.3)")
    if cfg.sft != bool(settings.vlm.adapter):
        need = "set vlm.adapter (MATHSOLVER_VLM__ADAPTER)" if cfg.sft else "unset vlm.adapter"
        raise ValueError(f"{cfg.name}: {need}")


def run_name(cfg: EvalConfig, settings: Settings, tag: str | None = None) -> str:
    parts = [cfg.name, PROMPT_VERSION, f"ms{settings.preprocess.max_side}"]
    if settings.vlm.adapter:
        parts.append(settings.vlm.adapter)
    if tag:
        parts.append(tag)
    return "_".join(parts)


def select(items: list[EvalItem], limit: int | None, seed: int = 0) -> list[EvalItem]:
    """A fixed random subset (same seed -> same questions), kept in file order."""
    if not limit or limit >= len(items):
        return items
    keep = set(random.Random(seed).sample(range(len(items)), limit))
    return [x for i, x in enumerate(items) if i in keep]


def outcome(
    item: EvalItem, final_answer: str | None, truncated: bool, problem: str | None = None
) -> tuple[str, str | None, str | None]:
    """(outcome, match method, chosen option letter) for one question."""
    if final_answer is None:
        return ("truncated" if truncated else "no_answer"), None, None
    if item.format == "mcq":
        letter, method = choice_letter(final_answer), "choice"
        if letter is None and item.options:
            letter, method = option_for_value(final_answer, item.options), "option_value"
        elif letter is None:  # no dataset options: fall back to the model's own transcription
            letter, method = option_for_value(final_answer, extract_options(problem)), "option_value_model"
        if letter is None:
            return "not_choice", None, None
        return ("correct" if letter == item.gt_answer.upper() else "wrong"), method, letter
    m = answers_match(final_answer, item.gt_answer)
    return ("correct" if m.correct else "wrong"), m.method, None


async def solve_one(pipeline: SolverPipeline, item: EvalItem, root: Path, use_ocr: bool) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "id": item.id, "source": item.source, "format": item.format, "medium": item.medium,
        "gt_answer": item.gt_answer,
    }
    try:
        r = await pipeline.solve(item.image_path(root).read_bytes(), use_ocr=use_ocr, request_id=item.id)
    except VLMError as e:
        return {**rec, "outcome": "error", "error": f"{type(e).__name__}: {e}"}
    out, method, letter = outcome(item, r.final_answer, r.truncated, r.problem)
    return {
        **rec,
        "pred": r.final_answer,
        "pred_choice": letter,
        "outcome": out,
        "match_method": method,
        "format_ok": r.format_ok,
        "truncated": r.truncated,
        "total_ms": r.timing.total_ms,
        "vlm_ms": r.timing.vlm_ms,
        "prompt_tokens": r.usage.prompt_tokens,
        "completion_tokens": r.usage.completion_tokens,
        "problem": r.problem,
        "raw_output": r.raw_output,
    }


def load_done(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    recs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    # Failed requests are retried on resume.
    return {r["id"]: r for r in recs if r["outcome"] != "error"}


async def run_eval(
    items: list[EvalItem],
    root: Path,
    settings: Settings,
    cfg: EvalConfig,
    out_dir: Path,
    *,
    client: VLMClient | None = None,
    ocr: OCREngine | None = None,
    concurrency: int = 4,
    progress: bool = True,
) -> dict[str, Any]:
    check_config(cfg, settings, ocr)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "predictions.jsonl"
    done = load_done(pred_path)
    by_id = {x.id: x for x in items}
    # Re-score saved outputs: the scoring rules or labels may have changed, the outputs did not.
    done = {rid: _rescore_record(by_id[rid], rec) if rid in by_id else rec for rid, rec in done.items()}
    # Rewrite without the failed records so the file holds one line per id.
    pred_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in done.values()), encoding="utf-8")
    todo = [x for x in items if x.id not in done]

    own_client = client is None
    client = client or VLMClient(settings.vlm)
    pipeline = SolverPipeline(settings, client, ocr)
    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()
    n_done, t0 = 0, time.perf_counter()

    async def worker(item: EvalItem) -> None:
        nonlocal n_done
        async with sem:
            rec = await solve_one(pipeline, item, root, cfg.use_ocr)
        async with lock:
            done[item.id] = rec
            with pred_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_done += 1
            if progress:
                acc = sum(r["outcome"] == "correct" for r in done.values()) / len(done)
                print(f"\r{n_done}/{len(todo)} new, accuracy so far {acc:.1%}, "
                      f"{time.perf_counter() - t0:.0f}s", end="", flush=True)

    try:
        await asyncio.gather(*(worker(x) for x in todo))
    finally:
        if own_client:
            await client.aclose()
    if progress and todo:
        print()

    records = [done[x.id] for x in items if x.id in done]
    assert {r["id"] for r in records} == {x.id for x in items}
    meta = {
        "run": out_dir.name, "config": cfg.name, "prompt_version": PROMPT_VERSION,
        "model": settings.vlm.model, "adapter": settings.vlm.adapter,
        "max_side": settings.preprocess.max_side, "use_ocr": cfg.use_ocr,
        "ocr_engine": getattr(ocr, "name", None), "sampling": settings.vlm.sampling.model_dump(),
        "concurrency": concurrency,
    }
    return _write_summary(out_dir, records, meta)


def _rescore_record(item: EvalItem, rec: dict) -> dict:
    if rec["outcome"] == "error":
        return rec
    out, method, letter = outcome(item, rec.get("pred"), rec.get("truncated", False), rec.get("problem"))
    return {**rec, "outcome": out, "match_method": method, "pred_choice": letter}


def rescore(out_dir: Path, items: list[EvalItem]) -> dict[str, Any]:
    """Score a finished run again from its saved outputs (no generation), keeping its settings.

    Use after the scoring rules or the labels (e.g. options) change.
    """
    by_id = {x.id: x for x in items}
    pred_path = out_dir / "predictions.jsonl"
    recs = [json.loads(line) for line in pred_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    missing = [r["id"] for r in recs if r["id"] not in by_id]
    if missing:
        raise ValueError(f"{len(missing)} predictions have no label, e.g. {missing[0]}")
    recs = [_rescore_record(by_id[r["id"]], r) for r in recs]
    pred_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")
    old = json.loads((out_dir / "summary.json").read_text())
    meta = {k: old.get(k) for k in ("run", "config", "prompt_version", "model", "adapter", "max_side",
                                     "use_ocr", "ocr_engine", "sampling", "concurrency")}
    return _write_summary(out_dir, recs, meta)


def _write_summary(out_dir: Path, records: list[dict], meta: dict[str, Any]) -> dict[str, Any]:
    summary = {**summarize(records), **meta}
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    (out_dir / "report.md").write_text(render_report(summary, records))
    return summary


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    v = sorted(values)
    return v[min(len(v) - 1, int(q * len(v)))]


def _is_strict(r: dict) -> bool:
    return r["outcome"] == "correct" and not str(r.get("match_method") or "").startswith("option_value")


def _acc(records: list[dict]) -> dict[str, Any]:
    n = len(records)
    c = sum(r["outcome"] == "correct" for r in records)
    st = sum(map(_is_strict, records))
    return {"n": n, "correct": c, "accuracy": round(c / n, 4) if n else None,
            "strict_correct": st, "strict_accuracy": round(st / n, 4) if n else None}


def summarize(records: list[dict]) -> dict[str, Any]:
    ok = [r for r in records if r["outcome"] != "error"]
    groups: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        for key in ("source", "format", "medium"):
            groups[key][r[key]].append(r)
    total = [r["total_ms"] for r in ok]
    mcq = [r for r in ok if r["format"] == "mcq"]
    return {
        **_acc(records),
        "outcomes": dict(Counter(r["outcome"] for r in records).most_common()),
        # MCQ answers boxed as a value; letter found via dataset options / the model's transcription
        "option_value_mapped": {
            src: {"n": sum(r.get("match_method") == m for r in records),
                  "correct": sum(r.get("match_method") == m and r["outcome"] == "correct" for r in records)}
            for src, m in (("dataset", "option_value"), ("model", "option_value_model"))
        },
        "by": {k: {v: _acc(rs) for v, rs in sorted(g.items())} for k, g in groups.items()},
        "format_ok_rate": round(sum(r["format_ok"] for r in ok) / len(ok), 4) if ok else None,
        "latency_ms": {"p50": _pct(total, 0.5), "p95": _pct(total, 0.95)},
        "completion_tokens_mean": round(sum(r["completion_tokens"] for r in ok) / len(ok), 1) if ok else None,
        # A model that always says "A" scores ~25% on balanced A-D data: show the bias.
        "mcq_pred_letters": dict(sorted(Counter(r.get("pred_choice") or "-" for r in mcq).items())),
        "mcq_gold_letters": dict(sorted(Counter(r["gt_answer"] for r in mcq).items())),
    }


def _f(v: float | None, spec: str, scale: float = 1.0) -> str:
    return "n/a" if v is None else format(v / scale, spec)


def render_report(s: dict[str, Any], records: list[dict]) -> str:
    lat = s["latency_ms"]
    lines = [
        f"# Eval `{s['run']}`", "",
        f"config `{s['config']}` · prompt {s['prompt_version']} · model {s['model']}"
        f"{' + ' + s['adapter'] if s['adapter'] else ''} · max_side {s['max_side']} · OCR {s['ocr_engine'] or 'off'}", "",
        f"**Solved {s['correct']}/{s['n']} = {s['accuracy']:.1%}** · strict (letter boxed) "
        f"{s['strict_correct']}/{s['n']} = {s['strict_accuracy']:.1%} · format_ok {_f(s['format_ok_rate'], '.1%')} · "
        f"latency p50 {_f(lat['p50'], '.1f', 1000)}s, p95 {_f(lat['p95'], '.1f', 1000)}s · "
        f"{_f(s['completion_tokens_mean'], '.0f')} tokens/answer", "",
        "MCQ answers boxed as a value and mapped to an option: "
        + ", ".join(f"{v['n']} via {k} options ({v['correct']} correct)" for k, v in s["option_value_mapped"].items()),
        "",
        "| outcome | n |", "|---|---|", *[f"| {k} | {v} |" for k, v in s["outcomes"].items()], "",
    ]
    for key, groups in s["by"].items():
        if len(groups) > 1:
            lines += [f"| {key} | n | solved | strict |", "|---|---|---|---|",
                      *[f"| {g} | {a['n']} | {a['accuracy']:.1%} | {a['strict_accuracy']:.1%} |"
                        for g, a in groups.items()], ""]
    if s["mcq_pred_letters"]:
        lines += [f"MCQ letters predicted {s['mcq_pred_letters']} vs gold {s['mcq_gold_letters']}", ""]
    bad = [r for r in records if r["outcome"] in ("not_choice", "no_answer", "truncated", "error")][:15]
    if bad:
        lines += ["## Unanswered / unscorable (first 15)", "", "| id | outcome | pred |", "|---|---|---|"]
        lines += [f"| {r['id']} | {r['outcome']} | `{(r.get('pred') or r.get('error') or '')[:60]}` |" for r in bad]
        lines.append("")
    return "\n".join(lines)


def ablation_table(results_dir: Path = RESULTS_DIR) -> str:
    rows = []
    for p in sorted(results_dir.glob("*/summary.json")):
        s = json.loads(p.read_text())
        rows.append(
            f"| {s['run']} | {s['config']} | {s['prompt_version']} | {s['max_side']} | {s['n']} | "
            f"**{s['accuracy']:.1%}** | {s['strict_accuracy']:.1%} | {_f(s['format_ok_rate'], '.1%')} | "
            f"{s['outcomes'].get('not_choice', 0) + s['outcomes'].get('no_answer', 0) + s['outcomes'].get('truncated', 0)} | "
            f"{_f(s['latency_ms']['p50'], '.1f', 1000)}s / {_f(s['latency_ms']['p95'], '.1f', 1000)}s |"
        )
    head = ["# Ablation", "",
            "| run | config | prompt | max_side | n | solved | strict | format_ok | unanswered | latency p50 / p95 |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    return "\n".join(head + rows) + "\n"
