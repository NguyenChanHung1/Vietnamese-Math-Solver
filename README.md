# Multimodal Math Solver

Chụp ảnh đề toán → Qwen2.5-VL-3B (tự host bằng vLLM) → lời giải từng bước bằng tiếng Việt + đáp án `\boxed{}`.

```
Ảnh ──► FastAPI :8080 ──► tiền xử lý (EXIF, ≤1024px) ──► [OCR, tùy chọn] ──► vLLM :8001 (Qwen2.5-VL-3B, BF16)
                                                                                  │
JSON / SSE ◄── parse <problem> · <think> · các bước · \boxed{} ◄──────────────────┘
```

## Chạy nhanh

```bash
make install     # uv sync (Python 3.12)
make download    # tải Qwen2.5-VL-3B vào /data/hf-cache (chạy lại không tải lại)
make vlm         # vLLM trên :8001, ~10.3GB VRAM — tắt server 14B trước
make api         # API trên :8080 (host/port trong configs/inference.yaml)

make health                               # {"status":"ok","vlm":true,"ocr":null}
make solve SAMPLE=data/samples/geo_01.png # gọi /v1/solve
make vlm-stop                             # trả GPU
```

`make help` liệt kê mọi lệnh. vLLM chạy trong container `vllm/vllm-openai`, không cài trong venv của project;
`.env` (gitignored) có thể chứa `HF_TOKEN` cho bước download.

## API

| Method | Path | Mô tả |
|---|---|---|
| `POST` | `/v1/solve` | multipart `image` (+ `use_ocr`, mặc định `true`) → `SolveResult` JSON |
| `POST` | `/v1/solve/stream` | như trên, trả về Server-Sent Events để hiển thị dần |
| `GET` | `/health` | `200 ok` / `503 degraded` tùy vLLM có đang phục vụ model không |
| `GET` | `/v1/info` | model, adapter, phiên bản prompt, OCR engine, giới hạn |
| `GET` | `/docs` | Swagger UI |

**`SolveResult`** ([models/solve.py](src/models/solve.py)): `problem` (đề do model chép lại), `think`, `steps[]`,
`final_answer`, `answer_parsed`, `format_ok`, `issues[]`, `truncated`, `raw_output`, `ocr`,
`timing` (preprocess/ocr/vlm/total ms), `usage` (token), `model` (tên, adapter, `prompt_version`), `request_id`.

**Streaming** (`/v1/solve/stream`), mỗi sự kiện là `event: <tên>` + `data: <json>`:
`meta` {request_id, model, prompt_version} → nhiều `delta` {section: `problem`|`think`|`solution`, text}
→ `done` (SolveResult đầy đủ). Lỗi model giữa chừng → sự kiện `error`. App có thể ẩn section `think`.

```bash
curl -N -F image=@data/samples/print_08.png localhost:8080/v1/solve/stream
```

**Lỗi** — luôn có dạng `{"error": {"code", "message"}, "request_id"}`:

| HTTP | code | Ý nghĩa với client |
|---|---|---|
| 400 | `invalid_image` | không đọc được ảnh → chụp/chọn lại |
| 413 | `file_too_large` | vượt `api.max_upload_mb` (10MB) |
| 415 | `unsupported_type` | chỉ nhận PNG / JPEG / WebP / BMP |
| 422 | `validation_error` | thiếu trường / form sai |
| 502 | `vlm_error` | model server từ chối request |
| 503 | `vlm_unavailable` / `server_busy` | model down, hoặc quá `max_concurrency` lâu hơn `queue_timeout_s` → thử lại theo `Retry-After` |

Mỗi response có header `X-Request-ID` (client có thể tự gửi để đối chiếu log). Log là JSON, mỗi request một dòng.

## Số đo hiện tại (RTX 4060 Ti 16GB, BF16, prompt v4–v7)

| | |
|---|---|
| VRAM | 10.3GB (`gpu-memory-utilization 0.75`), trọng số 7.16 GiB |
| Tốc độ sinh | ~40 token/s; 1 bài 4–10s |
| Streaming | chữ đầu tiên sau ~0.2s |
| 5 request song song | chậm nhất 11.6s với `max_concurrency: 4` (20.5s với 2) |
| 10 ảnh mẫu tổng hợp | đúng format 10/10, đáp án 10/10, bước giải tiếng Việt 9/10 |

Các ảnh mẫu đều là ảnh sinh bằng máy; số đo trên ảnh chụp thật sẽ có ở phần đánh giá (Phase 3).

## Đánh giá trên đề thi thật (ViExam, 456 câu Toán trắc nghiệm A–D)

Base model, không OCR, prompt v7, greedy. Chạy bằng `make eval` (vLLM `MAX_SEQS=16`). Đoán ngẫu nhiên đạt 25%.

| max_side | **solved** | strict | không trả lời được* | latency p50 / p95 |
|---|---|---|---|---|
| 1024 | **32.9%** (150/456) | 18.6% (85/456) | 69 | 15.4s / 68.5s |
| 1536 | 32.7% (149/456) | 18.0% | 69 | 20.6s / 81.7s |

- **strict**: model đóng khung đúng chữ cái (đo cả format lẫn toán). **solved**: đúng chữ cái, *hoặc* model đóng khung
  giá trị (`\boxed{213}`) và giá trị đó trùng đúng một phương án và là phương án đúng (chỉ đo toán).
  1024px: 140 câu model ghi giá trị thay vì chữ cái, 64 câu trong đó đúng.
- Phương án A–D của mỗi câu đọc từ ảnh một lần ([scripts/extract_options.py](scripts/extract_options.py)): đọc hai lần
  ở 1536px và 2048px, chỉ lưu vào `labels.jsonl` khi hai lần khớp nhau và 4 phương án khác nhau → 432/456 câu
  (6/6 câu kiểm tra tay khớp ảnh). 24 câu còn lại ở `data/eval/options_review.json`; với chúng runner dùng phương
  án model tự chép trong `<problem>`.
- \* 36 câu giá trị không trùng phương án nào, 31 câu lặp đến hết 2048 token, 2 câu không có `\boxed{}`.
- Khoảng tin cậy 95% cỡ ±4 điểm; 1536px không giúp gì mà chậm hơn 34% → giữ `max_side: 1024`.
- Latency đo khi 16 request chạy cùng lúc, không phải latency một người dùng; bỏ các câu bị cắt thì p95 là 31s.
- Đổi luật chấm hoặc nhãn → `python -m evaluation --rescore` chấm lại mọi run từ output đã lưu, không cần GPU.

## Cấu trúc code

```
src/
  main.py              create_app() + `python -m main`
  cli.py               giải ảnh từ dòng lệnh
  api/routes/          health.py (/health, /v1/info) · solve.py (/v1/solve, /v1/solve/stream, kiểm tra upload) · router.py
  core/                config · event_handlers (lifespan) · errors · messages (mã lỗi) · concurrency · observability (log JSON, request id)
  models/              solve.py (SolveResult) · health.py — chỉ schema dữ liệu
  services/            solver.py (SolverPipeline) · preprocess · prompts · vlm_client · parser · streaming · answer_match
  evaluation/          dataset (data/eval) · runner (chấm điểm, báo cáo) · options (map giá trị → A–D) · `python -m evaluation`
```

`services/` là phần giải toán và không biết gì về HTTP, nên CLI, eval và fine-tune dùng lại được: nó chỉ import
`services/`, `models/` và `core.config`, không import FastAPI, `api/` hay phần còn lại của `core/`. `models/` chỉ chứa
schema dữ liệu. `tests/test_architecture.py` kiểm tra các luật này.

## Phát triển

```bash
make test           # 158 unit test, dùng server giả, không cần GPU
make dev            # API tự reload khi sửa code
make smoke          # CLI: python -m cli <ảnh> --brief
make check-format   # chạy prompt trên data/samples, báo format/đáp án/ngôn ngữ
make eval LIMIT=40  # chấm điểm trên data/eval → results/<run>/, bảng so sánh ở results/ablation.md
```

- Config: [configs/inference.yaml](configs/inference.yaml), ghi đè bằng biến môi trường `MATHSOLVER_*`
  (lồng nhau bằng `__`, ví dụ `MATHSOLVER_VLM__ADAPTER=sft-v1` để dùng LoRA sau khi fine-tune).
- Prompt và lịch sử các phiên bản v1–v7: [services/prompts.py](src/services/prompts.py).
- Ảnh mẫu: `data/samples/answers.json` — mỗi mục `id, file, type (print|handwritten|geometry), source (synthetic|real), gt_answer`.
  Thêm ảnh thật với `"source": "real"`; `scripts/make_synthetic_samples.py` giữ nguyên các mục này.
- Tập đánh giá: `make eval-data` tải 456 câu Toán của [ViExam](https://huggingface.co/datasets/anvo25/vmmu) (MIT, đề thi
  Việt Nam dạng ảnh, trắc nghiệm A–D) vào `data/eval/`. `labels.jsonl` và `manifest.json` (có revision dataset) nằm
  trong git, còn ảnh thì không. Có thể thêm ảnh chụp thật bằng các dòng `"source": "real"`. **Không bao giờ dùng ViExam để train.**
- `scripts/check_env.py` kiểm tra thư viện, GPU và các endpoint vLLM.
