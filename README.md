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

## Đánh giá trên đề thi thật (ViExam, 453 câu Toán trắc nghiệm A–D)

Base model, không OCR, prompt v7, greedy. Chạy bằng `make eval` (vLLM `MAX_SEQS=16`). Đoán ngẫu nhiên đạt 25%.

| max_side | **accuracy** | không trả lời được* | latency p50 / p95 |
|---|---|---|---|
| 1024 | **34.2%** (155/453) | 63 | 15.3s / 68.3s |
| 1536 | 32.2% (146/453) | 67 | 20.4s / 81.7s |

- Nhãn là **giá trị**, cùng dạng với dữ liệu train: `gt_answer` là nội dung phương án đúng (`(-1; 3)`, `x = 0`, hay
  một mệnh đề), chữ cái giữ riêng ở `gt_letter`. Model đóng khung chữ cái thì chữ cái được thay bằng nội dung phương
  án đó; đóng khung giá trị thì giá trị phải bằng phương án đúng và không bằng phương án sai nào (bỏ qua đơn vị,
  tiền tố `I =`, ký hiệu độ).
- Nhãn đã được làm sạch và kiểm tra lại với ảnh ([docs/eval_data.md](docs/eval_data.md)): phương án của 454 câu
  (432 đọc tự động rồi đối chiếu lại từng câu, 6 câu sai đã sửa; 22 đọc tay; 2 câu phương án là hình vẽ),
  11 đáp án chính thức sai đã thay (giữ gốc ở `meta.official_letter`), 3 câu không có đáp án đúng bị loại.
- \* 31 câu giá trị không trùng phương án nào, 30 câu lặp đến hết 2048 token, 2 câu không có `\boxed{}`.
- Khoảng tin cậy 95% cỡ ±4 điểm; 1536px không giúp gì mà chậm hơn 33% → giữ `max_side: 1024`.
- Latency đo khi 16 request chạy cùng lúc, không phải latency một người dùng; bỏ các câu bị cắt thì p95 là 31s.
- Đổi luật chấm hoặc nhãn → `python -m evaluation --rescore` chấm lại mọi run từ output đã lưu, không cần GPU.

### Chấm lời giải (reasoning)

Accuracy chỉ nhìn đáp án cuối. Từng lời giải (1024px) được chấm theo [docs/reasoning_rubric.md](docs/reasoning_rubric.md):
giám khảo (Claude) đọc ảnh đề, tự giải, rồi chấm phần chép đề, từng bước giải, lỗi đầu tiên và loại lỗi, và đáp án
có suy ra từ chính lời giải không. `python -m evaluation --judge-report RUN` tổng hợp.

| chỉ số | base v7 |
|---|---|
| accuracy (đáp án cuối) | 34.2% (155/453) |
| **reasoning-verified accuracy** (đúng đáp án *và* lời giải đúng, đọc đề đúng) | **6.2%** (28/453) |
| câu đúng đáp án nhưng lời giải sai / không dẫn tới đáp án | 127/155 (82%) |
| lời giải: đúng / sai / không có (lặp, bị cắt) | 6.6% / 85.9% / 7.5% |
| chép đề `<problem>`: đúng / sai nhẹ / sai làm đổi bài toán | 27% / 33% / 40% |

Lỗi đầu tiên: đọc sai bảng/đồ thị 189, sai khái niệm 136 (hay nhất: nhầm cực đại với giá trị lớn nhất, điểm cực
trị với giá trị cực trị), không đi tới kết luận 34, suy luận sai 30, bịa dữ kiện 17, tính sai 15. Phần lớn điểm
trên mức đoán (25%) là may: model chọn đúng phương án từ lập luận sai. Đọc bảng biến thiên/đồ thị là điểm yếu
lớn nhất, và là thứ SFT cần nhắm tới. Kiểm tra giám khảo: chấm lại tay 6 câu ngẫu nhiên, khớp 6/6.

## Dữ liệu fine-tune (Phase 4)

`uv run --group sft python scripts/build_sft_data.py` tải các nguồn (revision cố định), chuẩn hóa về một schema
(đáp án luôn là **giá trị**, không phải chữ cái), lọc trùng với tập đánh giá rồi chia tập vào `data/sft/`:

| split | nguồn | số câu | dùng để |
|---|---|---|---|
| train | GSM8K tiếng Việt (train) + Vietnamese-MATH (train, trừ 5%) | 13,846 | huấn luyện |
| val | GSM8K tiếng Việt (val) + 5% Vietnamese-MATH mỗi chủ đề | 1,123 | theo dõi overfit (cùng phân phối với train) |
| dev | Đề thi THPTQG 2017–2021 (Vietnamese-Entrance-Exam, phần Toán) | 186 | chọn checkpoint (gần phân phối với ViExam) |

ViExam chỉ dùng để chấm điểm cuối cùng. Lọc trùng ([training/dedup.py](src/training/dedup.py)) so mỗi câu với bản chép
đề ViExam của model (`data/eval/transcripts.jsonl`) và bộ phương án: trùng khi ≥80% n-gram ký tự của văn bản ngắn hơn
nằm trong văn bản kia, hoặc cùng bộ 4 phương án. Ngưỡng chỉnh bằng cách đọc các cặp: ≥0.9 là cùng một đề,
0.5–0.75 chỉ là cùng dạng bài khác số liệu. Kết quả: loại 2 câu THPTQG; các cặp từ 0.5 trở lên ở `data/sft/dedup_report.json`.

## Cấu trúc code

```
src/
  main.py              create_app() + `python -m main`
  cli.py               giải ảnh từ dòng lệnh
  api/routes/          health.py (/health, /v1/info) · solve.py (/v1/solve, /v1/solve/stream, kiểm tra upload) · router.py
  core/                config · event_handlers (lifespan) · errors · messages (mã lỗi) · concurrency · observability (log JSON, request id)
  models/              solve.py (SolveResult) · health.py — chỉ schema dữ liệu
  services/            solver.py (SolverPipeline) · preprocess · prompts · vlm_client · parser · streaming · answer_match
  evaluation/          dataset (data/eval) · runner (chấm điểm, báo cáo) · options (so giá trị với A–D) · `python -m evaluation`
  training/            sources (chuẩn hóa dữ liệu SFT) · dedup (lọc trùng với tập đánh giá)
```

`services/` là phần giải toán và không biết gì về HTTP, nên CLI, eval và fine-tune dùng lại được: nó chỉ import
`services/`, `models/` và `core.config`, không import FastAPI, `api/` hay phần còn lại của `core/`. `models/` chỉ chứa
schema dữ liệu. `tests/test_architecture.py` kiểm tra các luật này.

## Phát triển

```bash
make test           # 186 unit test, dùng server giả, không cần GPU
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
