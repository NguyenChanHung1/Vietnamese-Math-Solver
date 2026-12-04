# Multimodal Math Solver (OCR-Augmented VLM)

Chụp ảnh đề toán → Math-OCR + Qwen2.5-VL → lời giải từng bước + `\boxed{}`.

## Setup (Phase 0)
```bash
uv sync                                       # tạo .venv (Python 3.12)
uv run python scripts/check_env.py            # kiểm tra deps, GPU, vLLM endpoints
uv run python scripts/make_synthetic_samples.py   # sinh ảnh đề in vào data/samples/
```

vLLM **không** cài trong project venv: model được serve bởi một process vLLM riêng
(OpenAI-compatible). Port mặc định cho VLM là `8001` (`configs/inference.yaml`),
vì `8000` đang dùng cho server Qwen2.5-14B có sẵn.

## Sample data
`data/samples/answers.json` — mỗi mục: `id, file, type (print|handwritten|geometry), source (synthetic|real), gt_answer`.
Ảnh thật (chụp điện thoại, viết tay) thêm thủ công với `"source": "real"`; script sinh ảnh sẽ giữ nguyên các mục này.

## Inference (Phase 1)
```bash
scripts/serve_vlm.sh download     # once per model (idempotent)
scripts/serve_vlm.sh start        # vLLM on :8001, ~10.3GB VRAM; `stop` to free the GPU

uv run python -m mathsolver.cli data/samples/geo_01.png            # full SolveResult JSON
uv run python -m mathsolver.cli data/samples/*.png --brief         # readable summary
uv run python scripts/check_format.py                              # prompt format/answer check
uv run pytest -q                                                   # unit tests (no GPU needed)
```
Output contract: `src/mathsolver/schemas.py` (`SolveResult`). Config: `configs/inference.yaml`,
overridable with `MATHSOLVER_*` env vars (e.g. `MATHSOLVER_VLM__ADAPTER=sft-v1`).
