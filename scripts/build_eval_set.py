"""Task 3.1: build the evaluation set in data/eval/.

Source: ViExam (HF anvo25/vmmu, MIT), the Math subject of split full_vqa: 456 Vietnamese exam
questions, each an image containing the question, figures and four options A-D.
Only those rows are fetched (through the HF dataset viewer API), not the 1.2 GB parquet.

Output:
  data/eval/images/<id>.png      (gitignored; re-create with this script)
  data/eval/labels.jsonl         one JSON object per question (committed)
  data/eval/manifest.json        source, dataset revision, counts (committed)

labels.jsonl fields: id, image, source, format (mcq|open), medium (print|photo|handwritten),
lang, gt_letter (the correct option), gt_answer (its value: the option text once the options are
known, see evaluation.dataset), gt_problem (transcription, null when unknown), options, meta.
Rows from other sources already in labels.jsonl (e.g. your own photos, source "real") are kept,
and so are "options" (scripts/extract_options.py or by hand), "gt_problem" and the notes in
"meta" added to ViExam rows later.

ViExam is an evaluation benchmark: never train on it (Phase 4 must de-duplicate against it).

Usage: uv run python scripts/build_eval_set.py [--limit N]
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path

import httpx

from evaluation.dataset import value_answer

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "eval"
DATASET, CONFIG, SPLIT, SUBJECT = "anvo25/vmmu", "default", "full_vqa", "Math"
ROWS_API = "https://datasets-server.huggingface.co/rows"
PAGE = 100


async def dataset_revision(client: httpx.AsyncClient) -> str:
    r = await client.get(f"https://huggingface.co/api/datasets/{DATASET}")
    r.raise_for_status()
    return r.json()["sha"]


async def fetch_rows(client: httpx.AsyncClient) -> list[dict]:
    rows, offset, total = [], 0, None
    while total is None or offset < total:
        params = {"dataset": DATASET, "config": CONFIG, "split": SPLIT, "offset": offset, "length": PAGE}
        for attempt in range(5):
            r = await client.get(ROWS_API, params=params)
            if r.status_code == 200:
                break
            await asyncio.sleep(2 * (attempt + 1))
        r.raise_for_status()
        data = r.json()
        total = data["num_rows_total"]
        rows += [x["row"] for x in data["rows"] if x["row"]["subject"] == SUBJECT]
        offset += PAGE
        print(f"\rscanned {min(offset, total)}/{total} rows, {len(rows)} {SUBJECT}", end="", file=sys.stderr)
    print(file=sys.stderr)
    return rows


async def download(client: httpx.AsyncClient, sem: asyncio.Semaphore, url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    async with sem:
        for attempt in range(4):
            try:
                r = await client.get(url)
                r.raise_for_status()
                tmp = dest.with_suffix(".part")
                tmp.write_bytes(r.content)
                tmp.rename(dest)
                return
            except httpx.HTTPError:
                if attempt == 3:
                    raise
                await asyncio.sleep(2 * (attempt + 1))


def label(row: dict) -> dict:
    qid = "viexam_" + Path(row["image_path"]).stem
    return {
        "id": qid,
        "image": f"images/{qid}.png",
        "source": "viexam",
        "format": "mcq",
        "medium": "print",
        "lang": "vi",
        "gt_letter": row["ground_truth"],
        "gt_answer": row["ground_truth"],  # replaced by the option's value once options are known
        "gt_problem": None,
        "options": None,
        "meta": {"orig_id": row["ID"], "subject": row["subject"]},
    }


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="only the first N questions (quick tests)")
    args = ap.parse_args()

    (OUT / "images").mkdir(parents=True, exist_ok=True)
    async with httpx.AsyncClient(timeout=60, follow_redirects=True) as client:
        revision = await dataset_revision(client)
        manifest_path = OUT / "manifest.json"
        if manifest_path.exists():
            old = json.loads(manifest_path.read_text()).get("viexam", {}).get("revision")
            if old and old != revision:
                print(f"WARNING: {DATASET} changed since the last build ({old[:8]} -> {revision[:8]}); "
                      "results are not comparable with earlier runs.", file=sys.stderr)

        rows = await fetch_rows(client)
        rows.sort(key=lambda x: x["ID"])
        if args.limit:
            rows = rows[: args.limit]
        labels = [label(x) for x in rows]

        sem = asyncio.Semaphore(8)
        await asyncio.gather(*(download(client, sem, x["image"]["src"], OUT / lab["image"])
                               for x, lab in zip(rows, labels)))

    labels_path = OUT / "labels.jsonl"
    kept = []
    if labels_path.exists():
        old_rows = [json.loads(line) for line in labels_path.read_text().splitlines() if line.strip()]
        # Fields added after the build (scripts/extract_options.py, hand fixes) survive a rebuild.
        added = {x["id"]: x for x in old_rows if x.get("source") == "viexam"}
        for lab in labels:
            prev = added.get(lab["id"], {})
            for key in ("options", "gt_problem"):
                if prev.get(key):
                    lab[key] = prev[key]
            lab["meta"] = {**prev.get("meta", {}), **lab["meta"]}
            if lab["meta"].get("official_letter"):  # official key replaced after review
                lab["gt_letter"] = prev["gt_letter"]
            value_answer(lab)
        kept = [x for x in old_rows if x.get("source") != "viexam"]
    with labels_path.open("w", encoding="utf-8") as f:
        for x in kept + labels:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

    from collections import Counter
    manifest = {
        "viexam": {
            "dataset": DATASET, "config": CONFIG, "split": SPLIT, "subject": SUBJECT,
            "revision": revision, "license": "MIT", "count": len(labels),
            "answer_letters": dict(sorted(Counter(x["gt_letter"] for x in labels).items())),
            "keys_replaced": sum("official_letter" in x["meta"] for x in labels),
            "excluded": sum("excluded" in x["meta"] for x in labels),
            "with_options": sum(bool(x["options"]) for x in labels),
            "note": "evaluation only: never use for training",
        },
        "other_sources": dict(Counter(x["source"] for x in kept)),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(f"{len(labels)} ViExam + {len(kept)} other questions -> {labels_path.relative_to(ROOT)}")


if __name__ == "__main__":
    asyncio.run(main())
