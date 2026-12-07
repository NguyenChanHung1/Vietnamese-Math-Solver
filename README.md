# Multimodal Math Solver

Photo of a math problem → Qwen2.5-VL-3B (self-hosted with vLLM) → step-by-step solution in Vietnamese + a `\boxed{}` answer.

```mermaid
flowchart LR
    img([Image]) --> api["FastAPI :8080"]
    subgraph solver["SolverPipeline"]
        direction LR
        pre["Preprocess<br/>EXIF · ≤1024px"] --> ocr["OCR<br/>(optional)"]
        parse["Parse<br/>problem · think · steps · boxed"]
    end
    api --> pre
    ocr --> vlm[("vLLM :8001<br/>Qwen2.5-VL-3B · BF16")]
    vlm --> parse
    parse --> out([JSON / SSE])
    style ocr stroke-dasharray: 4 4
```

## Quick start

```bash
make install     # uv sync (Python 3.12)
make download    # fetch Qwen2.5-VL-3B into /data/hf-cache (re-running does not download again)
make vlm         # vLLM on :8001, ~10.3GB VRAM (stop the 14B server first)
make api         # API on :8080 (host/port in configs/inference.yaml)

make health                               # {"status":"ok","vlm":true,"ocr":null}
make solve SAMPLE=data/samples/geo_01.png # call /v1/solve
make vlm-stop                             # free the GPU
```

`make help` lists every command. vLLM runs in the `vllm/vllm-openai` container, not in the project's venv;
`.env` (gitignored) may hold `HF_TOKEN` for the download step.

## API

| Method | Path | Description |
|---|---|---|
| `POST` | `/v1/solve` | multipart `image` (+ `use_ocr`, default `true`) → `SolveResult` JSON |
| `POST` | `/v1/solve/stream` | same, as Server-Sent Events for progressive display |
| `GET` | `/health` | `200 ok` / `503 degraded` depending on whether vLLM is serving the model |
| `GET` | `/v1/info` | model, adapter, prompt version, OCR engine, limits |
| `GET` | `/docs` | Swagger UI |

**`SolveResult`** ([models/solve.py](src/models/solve.py)): `problem` (the problem as transcribed by the model), `think`,
`steps[]`, `final_answer`, `answer_parsed`, `format_ok`, `issues[]`, `truncated`, `raw_output`, `ocr`,
`timing` (preprocess/ocr/vlm/total ms), `usage` (tokens), `model` (name, adapter, `prompt_version`), `request_id`.

**Streaming** (`/v1/solve/stream`): each event is `event: <name>` + `data: <json>`:
`meta` {request_id, model, prompt_version} → many `delta` {section: `problem`|`think`|`solution`, text}
→ `done` (the full SolveResult). A model failure mid-stream sends an `error` event. Apps may hide the `think` section.

```bash
curl -N -F image=@data/samples/print_08.png localhost:8080/v1/solve/stream
```

**Errors** always have the shape `{"error": {"code", "message"}, "request_id"}`:

| HTTP | code | Meaning for the client |
|---|---|---|
| 400 | `invalid_image` | the image cannot be read → take/choose another |
| 413 | `file_too_large` | over `api.max_upload_mb` (10MB) |
| 415 | `unsupported_type` | only PNG / JPEG / WebP / BMP |
| 422 | `validation_error` | missing field / malformed form |
| 502 | `vlm_error` | the model server rejected the request |
| 503 | `vlm_unavailable` / `server_busy` | model down, or over `max_concurrency` for longer than `queue_timeout_s` → retry after `Retry-After` |

Every response carries an `X-Request-ID` header (clients may send their own to correlate logs). Logs are JSON, one line per request.

## Current numbers (RTX 4060 Ti 16GB, BF16, prompts v4–v7)

| | |
|---|---|
| VRAM | 10.3GB (`gpu-memory-utilization 0.75`), weights 7.16 GiB |
| Generation speed | ~40 tokens/s; 4–10s per problem |
| Streaming | first text after ~0.2s |
| 5 parallel requests | slowest 11.6s with `max_concurrency: 4` (20.5s with 2) |
| 10 synthetic sample images | format 10/10, answer 10/10, Vietnamese steps 9/10 |

The sample images are machine-generated; numbers on real exam images are in the evaluation section below.

## Evaluation on real exams (ViExam, 453 multiple-choice A–D math questions)

Base model, no OCR, prompt v7, greedy. Run with `make eval` (vLLM `MAX_SEQS=16`). Random guessing scores 25%.

| max_side | **accuracy** | unanswered* | latency p50 / p95 |
|---|---|---|---|
| 1024 | **34.2%** (155/453) | 63 | 15.3s / 68.3s |
| 1536 | 32.2% (146/453) | 67 | 20.4s / 81.7s |

- Labels are **values**, in the same form as the training data: `gt_answer` is the text of the correct option
  (`(-1; 3)`, `x = 0`, or a statement) and the letter is kept apart in `gt_letter`. A boxed letter stands for the text
  of its option; a boxed value must equal the correct option and no wrong one (units, an `I =` prefix and degree
  marks are ignored).
- The labels were cleaned and checked against the images ([docs/eval_data.md](docs/eval_data.md)): options for 454
  questions (432 read automatically and then re-checked one by one, 6 wrong ones fixed; 22 read by hand; 2 questions
  whose options are drawings), 11 wrong official keys replaced (the original kept in `meta.official_letter`), and
  3 questions with no correct option excluded.
- \* 31 boxed values match no option, 30 answers loop until the 2048-token limit, 2 have no `\boxed{}`.
- The 95% confidence interval is about ±4 points; 1536px does not help and is 33% slower → keep `max_side: 1024`.
- Latency is measured with 16 concurrent requests, not single-user latency; without the truncated answers p95 is 31s.
- After changing the scoring rules or the labels, `python -m evaluation --rescore` re-scores every run from the saved outputs, no GPU needed.

## Fine-tuning data (Phase 4)

`uv run --group sft python scripts/build_sft_data.py` downloads the sources (pinned revisions), normalises them to one
schema (answers are always **values**, never letters), removes overlaps with the evaluation set and writes the splits to `data/sft/`:

| split | source | questions | used for |
|---|---|---|---|
| train | Vietnamese GSM8K (train) + Vietnamese-MATH (train, minus 5%) | 13,777 | training |
| val | Vietnamese GSM8K (val) + 5% of Vietnamese-MATH per subject | 1,114 | tracking overfitting (same distribution as train) |
| dev | Vietnamese national exams 2017–2021 (Vietnamese-Entrance-Exam, math) | 182 | checkpoint selection (close to ViExam's distribution) |

78 Vietnamese GSM8K problems are dropped because the translation carries more after a line break (the
translator's solution or an English back-translation): an image of them would show the answer. In the national-exam
set, LaTeX damaged by escaping (`\big` stored as a backspace + `ig`, `\frac` as a form feed + `rac`, doubled
backslashes) is repaired, and 4 problems that hold terminal colour codes are dropped.

ViExam is used only for the final score. Deduplication ([training/dedup.py](src/training/dedup.py)) compares each question
with the model's transcriptions of the ViExam questions (`data/eval/transcripts.jsonl`) and with their option sets: a pair
is a duplicate when ≥80% of the shorter text's character n-grams occur in the other, or when the four options are the same.
The threshold was set by reading pairs: ≥0.9 is the same problem, 0.5–0.75 is the same problem type with different numbers.
Result: 2 national-exam questions dropped; all pairs from 0.5 up are listed in `data/sft/dedup_report.json`.

### Problem images (Task 4.3)

`make sft-images` (or `uv run python scripts/render_problems.py`) typesets every problem as an exam-style page
with XeLaTeX and saves it as PNG in `data/sft/images/<split>/<id>.png` (CPU only, ~15 minutes for 15k problems
with 18 processes; images that already exist are skipped). `make sft-images SAMPLE=20` renders a few to look at.

- Every image gets its own look, drawn from a generator seeded with the problem id (the same image on every run):
  text and math font (Times New Roman in 40% of images, also TeX Gyre Termes, Latin Modern, Tinos, Noto Serif,
  DejaVu Serif, Pagella, Arial), 11–14pt, line spacing, a 11–18cm text width, a "Câu 12:" / "Bài 3." / "Ví dụ 5."
  label or none, label colour, background tint, margins, and 800–1500 pixels across a full line.
- GSM8K problems are plain text and are escaped; MATH and national-exam problems are LaTeX.
- The 548 `[asy]` figures of MATH are drawn by Asymptote with the page's fonts, where they were in the text.
  [scripts/asy/](scripts/asy) holds stand-ins for the AoPS helpers they use (`rightanglemark`, `foot`, `MP`, `D`, …).
- `renders.jsonl` lists each image with its size and style; `failures.jsonl` lists the problems that could not be
  rendered, with the log. Of 15,073 problems, 14,884 have an image. The 189 others are left out of training: 175
  MATH translations with Chinese characters in them (a glyph missing from the font fails the render instead of
  being dropped silently), 8 with LaTeX broken by the translation, 6 figures that need AoPS-only modules or have
  broken code.
- Not covered by these sources: variation tables and function graphs as in Vietnamese exams; they need synthetic
  problems.

### Training targets (Task 4.4)

`uv run --group sft python scripts/build_targets.py --show 20` turns each problem's reference solution (from the
source dataset) into the reply format of the solver and writes `data/sft/targets/<split>.jsonl` (id, image, answer,
target, length in Qwen tokens) and `report.json`. No model is called; the build takes ~20 seconds.

```
<problem> the problem as printed in the image ([asy] figures become "(Hình vẽ)") </problem>
<think></think>                       empty: the sources have no separate reasoning
1. ... 2. ...                          the reference solution, split into steps of 150+ characters,
                                       never inside a formula; boxes inside the steps removed
\boxed{verified answer}
```

| split | problems | targets | target tokens (mean / p95 / max) |
|---|---|---|---|
| train | 13,777 | 13,221 | 247 / 527 / 1,704 |
| val | 1,114 | 1,088 | 236 / 468 / 1,373 |

Dropped from train: 336 solutions with Chinese characters, 178 problems without an image (Task 4.3), 21 whose
translated solution boxes a different answer than the verified one, 20 with the translator's own words left in
("dịch sang tiếng Việt là ..."), and 1 over 2,048 tokens (the generation limit). One epoch is ~14.2M tokens
(534 prompt + ~296 image + ~247 target per sample). The targets keep the quality of the machine translation
(some English words, occasionally a weak argument that still reaches the right answer).

## Code layout

```
src/
  main.py              create_app() + `python -m main`
  cli.py               solve an image from the command line
  api/routes/          health.py (/health, /v1/info) · solve.py (/v1/solve, /v1/solve/stream, upload checks) · router.py
  core/                config · event_handlers (lifespan) · errors · messages (error codes) · concurrency · observability (JSON logs, request id)
  models/              solve.py (SolveResult) · health.py (data schemas only)
  services/            solver.py (SolverPipeline) · preprocess · prompts · vlm_client · parser · streaming · answer_match
  evaluation/          dataset (data/eval) · runner (scoring, reports) · options (comparing values with A–D) · `python -m evaluation`
  training/            sources (normalising the SFT data) · dedup (removing overlaps with the evaluation set) · render (problem → LaTeX page) · targets (reference solution → training target)
```

`services/` is the solver and knows nothing about HTTP, so the CLI, evaluation and fine-tuning can reuse it: it imports
only `services/`, `models/` and `core.config`, never FastAPI, `api/` or the rest of `core/`. `models/` holds only data
schemas. `tests/test_architecture.py` enforces these rules.

## Development

```bash
make test           # 195 unit tests, with a fake model server, no GPU needed
make dev            # API with auto-reload
make smoke          # CLI: python -m cli <image> --brief
make check-format   # run the prompt on data/samples, report format/answer/language
make eval LIMIT=40  # score on data/eval → results/<run>/, comparison table in results/ablation.md
```

- Config: [configs/inference.yaml](configs/inference.yaml), overridden by `MATHSOLVER_*` environment variables
  (nested with `__`, e.g. `MATHSOLVER_VLM__ADAPTER=sft-v1` to use a LoRA adapter after fine-tuning).
- Prompt and the history of versions v1–v7: [services/prompts.py](src/services/prompts.py).
- Sample images: `data/samples/answers.json`, one entry per image: `id, file, type (print|handwritten|geometry), source (synthetic|real), gt_answer`.
  Add real photos with `"source": "real"`; `scripts/make_synthetic_samples.py` keeps those entries.
- Evaluation set: `make eval-data` downloads the 456 math questions of [ViExam](https://huggingface.co/datasets/anvo25/vmmu)
  (MIT; Vietnamese exam questions as images, multiple choice A–D) into `data/eval/`. `labels.jsonl` and `manifest.json`
  (with the dataset revision) are in git, the images are not. Real photos can be added as `"source": "real"` lines.
  **Never train on ViExam.**
- `scripts/check_env.py` checks the libraries, the GPU and the vLLM endpoints.
