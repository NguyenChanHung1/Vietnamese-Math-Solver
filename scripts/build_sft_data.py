"""Task 4.1 + 4.2: collect the SFT sources, remove eval duplicates, split train / val / dev.

Sources (pinned revisions, parquet under data/raw/sft/):
  gsm8k_vi  namfam/gsm8k-vietnamese        train -> train, val -> val, test -> not used
  math_vi   ura-hcmut/Vietnamese-MATH (MIT) train -> train (+5% per subject -> val), test -> not used
  thptqg    Intelligent-Internet/Vietnamese-Entrance-Exam, math only -> dev
            (Vietnamese national exam questions: closest to ViExam, so it selects checkpoints;
             ViExam itself is only used for the final score)

Decontamination: every item is matched against ViExam (the VLM's transcriptions of the 456
questions, data/eval/transcripts.jsonl, plus their option texts) and train/val items also against
dev. Duplicates are dropped and listed in data/sft/dedup_report.json with the near misses.

Output: data/sft/{train,val,dev}.jsonl (gitignored, rebuilt by this script), manifest.json.

Usage: uv run --group sft python scripts/build_sft_data.py
       [--transcripts-from results/base_no_ocr_v7_ms1024 results/base_no_ocr_v7_ms1536]
"""
import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import httpx
import pyarrow.parquet as pq

from training.dedup import MIN_SHINGLES, THRESHOLD, DedupIndex, is_duplicate
from training.sources import SFTItem, from_gsm8k_vi, from_math_vi, from_thptqg

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "sft"
OUT = ROOT / "data" / "sft"
EVAL = ROOT / "data" / "eval"
SEED, VAL_FRACTION = 0, 0.05

SOURCES = {
    "namfam/gsm8k-vietnamese": "856da40f755ada5dc2a29f391d85162ea489038c",
    "ura-hcmut/Vietnamese-MATH": "f8edc7f8e2873e8b271391d4489c1eedc5456f40",
    "Intelligent-Internet/Vietnamese-Entrance-Exam": "e7441949821531a96a3c9e8c28071fd122f0ba48",
}
MATH_SUBJECTS = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra",
                 "number_theory", "prealgebra", "precalculus"]


def fetch(repo: str, path: str) -> Path:
    sha = SOURCES[repo]
    dest = RAW / repo.replace("/", "__") / sha[:8] / path
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/{repo}/resolve/{sha}/{path}"
        with httpx.stream("GET", url, follow_redirects=True, timeout=120) as r:
            r.raise_for_status()
            tmp = dest.with_suffix(".part")
            with tmp.open("wb") as f:
                for chunk in r.iter_bytes():
                    f.write(chunk)
            tmp.rename(dest)
    return dest


def rows(repo: str, path: str) -> list[dict]:
    return pq.read_table(fetch(repo, path)).to_pylist()


def load_sources() -> dict[str, list[SFTItem]]:
    out: dict[str, list[SFTItem]] = defaultdict(list)
    for split in ("train", "val"):  # gsm8k test is never used
        for r in rows("namfam/gsm8k-vietnamese", f"data/{split}-00000-of-00001.parquet"):
            if item := from_gsm8k_vi(r, split):
                out[f"gsm8k_vi/{split}"].append(item)
    for subject in MATH_SUBJECTS:
        for r in rows("ura-hcmut/Vietnamese-MATH", f"{subject}/train-00000-of-00001.parquet"):
            if item := from_math_vi(r, "train", subject):
                out["math_vi/train"].append(item)
    for r in rows("Intelligent-Internet/Vietnamese-Entrance-Exam", "data/train-00000-of-00001.parquet"):
        if item := from_thptqg(r):
            out["thptqg"].append(item)
    return out


def write_transcripts(runs: list[Path]) -> None:
    """data/eval/transcripts.jsonl: the VLM's <problem> transcriptions of every eval question."""
    texts: dict[str, list[str]] = defaultdict(list)
    for run in runs:
        for line in (run / "predictions.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r.get("problem") and r["problem"] not in texts[r["id"]]:
                texts[r["id"]].append(r["problem"])
    with (EVAL / "transcripts.jsonl").open("w", encoding="utf-8") as f:
        for qid in sorted(texts):
            f.write(json.dumps({"id": qid, "transcripts": texts[qid]}, ensure_ascii=False) + "\n")
    print(f"transcripts of {len(texts)} eval questions from {len(runs)} runs", file=sys.stderr)


def viexam_index() -> DedupIndex:
    path = EVAL / "transcripts.jsonl"
    if not path.exists():
        sys.exit(f"{path} missing: run with --transcripts-from <eval run dirs>")
    refs = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        for i, t in enumerate(r["transcripts"]):
            refs[f"{r['id']}#{i}"] = t
    labels = [json.loads(x) for x in (EVAL / "labels.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    opts = {f"{x['id']}#0": x["options"] for x in labels if x.get("options")}
    return DedupIndex(refs, opts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--transcripts-from", nargs="+", type=Path, help="eval run dirs to take transcriptions from")
    args = ap.parse_args()
    if args.transcripts_from:
        write_transcripts(args.transcripts_from)

    src = load_sources()
    print({k: len(v) for k, v in src.items()}, file=sys.stderr)

    vx = viexam_index()
    report: dict[str, list] = {"viexam": [], "dev": []}
    clean: dict[str, list[SFTItem]] = {}
    for key, items in src.items():
        keep = []
        for it in items:
            m = vx.best(it.id, it.problem, it.choices)
            if m and (m.same_options or m.containment >= 0.5):
                report["viexam"].append({**m.__dict__, "dropped": is_duplicate(m), "text": it.problem[:200]})
            if not is_duplicate(m):
                keep.append(it)
        clean[key] = keep

    dev = clean.pop("thptqg")
    dev_index = DedupIndex({x.id: x.problem for x in dev}, {x.id: x.choices for x in dev if x.choices})
    for key, items in clean.items():
        keep = []
        for it in items:
            m = dev_index.best(it.id, it.problem, it.choices)
            if m and m.containment >= 0.5:
                report["dev"].append({**m.__dict__, "dropped": is_duplicate(m), "text": it.problem[:200]})
            if not is_duplicate(m):
                keep.append(it)
        clean[key] = keep

    # val: gsm8k's own val split + a fixed 5% of each MATH subject
    rng = random.Random(SEED)
    by_subject: dict[str, list[SFTItem]] = defaultdict(list)
    for it in clean["math_vi/train"]:
        by_subject[it.meta["subject"]].append(it)
    math_val = {x.id for items in by_subject.values()
                for x in rng.sample(items, max(1, round(VAL_FRACTION * len(items))))}
    splits = {
        "train": clean["gsm8k_vi/train"] + [x for x in clean["math_vi/train"] if x.id not in math_val],
        "val": clean["gsm8k_vi/val"] + [x for x in clean["math_vi/train"] if x.id in math_val],
        "dev": dev,
    }
    ids = [x.id for s in splits.values() for x in s]
    assert len(ids) == len(set(ids)), "duplicate ids across splits"

    OUT.mkdir(parents=True, exist_ok=True)
    for name, items in splits.items():
        with (OUT / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for it in items:
                f.write(it.model_dump_json() + "\n")
    dropped = {k: sum(r["dropped"] for r in v) for k, v in report.items()}
    manifest = {
        "sources": {repo: {"revision": sha} for repo, sha in SOURCES.items()},
        "seed": SEED, "val_fraction_math": VAL_FRACTION,
        "dedup": {"against": "ViExam transcriptions + options, and dev", "containment_threshold": THRESHOLD,
                  "min_shingles": MIN_SHINGLES, "dropped": dropped},
        "splits": {name: dict(Counter(x.source for x in items)) | {"total": len(items)}
                   for name, items in splits.items()},
        "dev_mcq": sum(x.choices is not None for x in dev),
        "note": "ViExam is evaluation only; dev (national exams) selects checkpoints; never train on either",
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    (OUT / "dedup_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(manifest["splits"], ensure_ascii=False), "| dropped", dropped)


if __name__ == "__main__":
    main()
