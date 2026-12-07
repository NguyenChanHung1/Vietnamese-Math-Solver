"""Task 3.4: reasoning evaluation, i.e. grading the solution and not only the boxed answer.

A judge reads each question image and the model's output and writes one Verdict per question
(rubric: docs/reasoning_rubric.md). This module only prepares the judge's inputs and checks and
aggregates the verdicts; the judging itself is done outside the code (Claude as the grader).

  results/<run>/judge/input_NN.jsonl     what the judge sees, in shards
  results/<run>/judge/verdict_NN.jsonl   one Verdict per line, written by the judge
  results/<run>/judge/summary.json, report.md
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from evaluation.dataset import EvalItem

ErrorType = Literal["misread", "concept", "calculation", "logic", "hallucination", "incomplete", "answer_mismatch"]


class Verdict(BaseModel):
    id: str
    transcription: Literal["faithful", "minor", "major", "missing"]
    reasoning: Literal["valid", "flawed", "absent"]
    first_error: str | None = None
    error_type: ErrorType | None = None
    answer_supported: bool
    answer_equivalent: bool
    gold_ok: bool = True
    note: str = Field(default="", max_length=400)

    @model_validator(mode="after")
    def _error_iff_not_valid(self) -> Verdict:
        if (self.reasoning == "valid") != (self.error_type is None):
            raise ValueError(f"{self.id}: error_type must be null exactly when reasoning is valid")
        return self


def prepare(run_dir: Path, items: list[EvalItem], eval_root: Path, shards: int) -> list[Path]:
    """Write the judge's input shards from a finished run (errors are skipped)."""
    by_id = {x.id: x for x in items}
    recs = [json.loads(x) for x in (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    recs = sorted((r for r in recs if r["outcome"] != "error"), key=lambda r: r["id"])
    out = run_dir / "judge"
    out.mkdir(exist_ok=True)
    paths = []
    for k in range(shards):
        path = out / f"input_{k:02d}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for r in recs[k::shards]:
                item = by_id[r["id"]]
                f.write(json.dumps({
                    "id": r["id"], "image": str(item.image_path(eval_root).resolve()),
                    "gt_letter": item.gt_letter, "gt_answer": item.gt_answer, "options": item.options,
                    "auto_outcome": r["outcome"], "pred": r.get("pred"), "truncated": r.get("truncated"),
                    "raw_output": r.get("raw_output"),
                }, ensure_ascii=False) + "\n")
        paths.append(path)
    return paths


def load_verdicts(run_dir: Path, misplaced: list[str] | None = None) -> dict[str, Verdict]:
    """All verdicts of a run; fails on a bad line or a question judged twice.

    verdict_NN.jsonl only counts for the ids of input_NN.jsonl (parallel judges once wrote into each
    other's files); other lines are skipped and their ids appended to `misplaced`.
    """
    out: dict[str, Verdict] = {}
    for path in sorted((run_dir / "judge").glob("verdict_*.jsonl")):
        inp = path.with_name(path.name.replace("verdict_", "input_"))
        own = {json.loads(x)["id"] for x in inp.read_text(encoding="utf-8").splitlines()} if inp.exists() else None
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                v = Verdict.model_validate_json(line)
            except ValueError as e:
                raise ValueError(f"{path.name}:{n}: {e}") from e
            if own is not None and v.id not in own:
                if misplaced is not None:
                    misplaced.append(f"{path.name}:{v.id}")
                continue
            if v.id in out:
                raise ValueError(f"{path.name}:{n}: {v.id} judged twice")
            out[v.id] = v
    return out


def verified(outcome: str, v: Verdict) -> bool:
    """Right answer reached by sound reasoning on a correctly read problem."""
    return (outcome == "correct" and v.reasoning == "valid" and v.transcription != "major"
            and v.answer_supported)


def summarize(run_dir: Path) -> dict[str, Any]:
    recs = {r["id"]: r for r in map(json.loads, (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines())}
    misplaced: list[str] = []
    vs = load_verdicts(run_dir, misplaced)
    missing = sorted(i for i in set(recs) - set(vs) if recs[i]["outcome"] != "excluded")
    unknown = sorted(set(vs) - set(recs))
    if unknown:
        raise ValueError(f"verdicts for unknown ids, e.g. {unknown[0]}")
    # questions removed from scoring after the run (outcome "excluded") are not counted
    judged = [(recs[i], v) for i, v in vs.items() if recs[i]["outcome"] != "excluded"]
    n = len(judged)
    correct = [(r, v) for r, v in judged if r["outcome"] == "correct"]
    ok = [(r, v) for r, v in correct if verified(r["outcome"], v)]
    flawed = [v for _, v in judged if v.reasoning != "valid"]

    def share(c: Counter) -> dict[str, dict[str, float]]:
        return {k: {"n": m, "share": round(m / n, 4)} for k, m in c.most_common()}

    return {
        "run": run_dir.name, "judged": n, "not_judged": len(missing), "misplaced_lines_skipped": len(misplaced),
        "accuracy": round(len(correct) / n, 4) if n else None,
        "reasoning_verified_accuracy": round(len(ok) / n, 4) if n else None,
        "lucky_among_correct": {"n": len(correct) - len(ok),
                                "share": round(1 - len(ok) / len(correct), 4) if correct else None},
        "reasoning": share(Counter(v.reasoning for _, v in judged)),
        "transcription": share(Counter(v.transcription for _, v in judged)),
        "first_error_type": {k: m for k, m in Counter(v.error_type for v in flawed).most_common()},
        "error_type_on_wrong_answers": dict(Counter(
            v.error_type for r, v in judged if r["outcome"] != "correct" and v.error_type).most_common()),
        "error_type_on_lucky": dict(Counter(
            v.error_type or "unsupported" for r, v in correct if not verified(r["outcome"], v)).most_common()),
        "answer_unsupported": sum(not v.answer_supported for _, v in judged),
        # where the judge and the automatic scorer disagree about the final answer
        "scorer_disagreements": [
            {"id": r["id"], "auto": r["outcome"], "judge_equivalent": v.answer_equivalent, "pred": r.get("pred"),
             "gt_answer": r["gt_answer"], "note": v.note}
            for r, v in judged if (r["outcome"] == "correct") != v.answer_equivalent],
        "gold_disputed": [{"id": v.id, "note": v.note} for _, v in judged if not v.gold_ok],
    }


def render_report(s: dict[str, Any], verdicts: dict[str, Verdict], recs: dict[str, dict]) -> str:
    def pct(x: float | None) -> str:
        return "-" if x is None else f"{x:.1%}"

    lines = [
        f"# Reasoning evaluation: {s['run']}", "",
        f"Judged {s['judged']} questions (rubric: docs/reasoning_rubric.md).", "",
        "| metric | value |", "|---|---|",
        f"| accuracy (final answer) | {pct(s['accuracy'])} |",
        f"| **reasoning-verified accuracy** | **{pct(s['reasoning_verified_accuracy'])}** |",
        f"| correct answers without sound reasoning | {s['lucky_among_correct']['n']} "
        f"({pct(s['lucky_among_correct']['share'])} of correct) |",
        f"| boxed answer not supported by own reasoning | {s['answer_unsupported']} |", "",
        "| reasoning | n | share |", "|---|---|---|",
        *[f"| {k} | {v['n']} | {pct(v['share'])} |" for k, v in s["reasoning"].items()], "",
        "| transcription of the problem | n | share |", "|---|---|---|",
        *[f"| {k} | {v['n']} | {pct(v['share'])} |" for k, v in s["transcription"].items()], "",
        "| first error | all | on wrong answers | on lucky correct |", "|---|---|---|---|",
        *[f"| {k} | {m} | {s['error_type_on_wrong_answers'].get(k, 0)} | {s['error_type_on_lucky'].get(k, 0)} |"
          for k, m in s["first_error_type"].items()], "",
        f"Scorer disagreements: {len(s['scorer_disagreements'])}; disputed official answers: "
        f"{len(s['gold_disputed'])}.", "",
    ]
    for title, rows in (("Scorer disagreements", s["scorer_disagreements"]), ("Disputed answers", s["gold_disputed"])):
        if rows:
            lines += [f"## {title}", "", *[f"- `{r['id']}`: {r.get('note', '')}" for r in rows], ""]
    lucky = [i for i, v in verdicts.items() if recs[i]["outcome"] == "correct" and not verified("correct", v)]
    if lucky:
        lines += ["## Correct answer, unsound reasoning", "",
                  *[f"- `{i}` ({verdicts[i].error_type or 'unsupported'}): {verdicts[i].note}" for i in sorted(lucky)], ""]
    return "\n".join(lines)


def write_summary(run_dir: Path) -> dict[str, Any]:
    s = summarize(run_dir)
    recs = {r["id"]: r for r in map(json.loads, (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines())}
    out = run_dir / "judge"
    (out / "summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=2) + "\n")
    (out / "report.md").write_text(render_report(s, load_verdicts(run_dir), recs))
    return s
