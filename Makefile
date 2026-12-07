# Common tasks. `make help` lists them.
.DEFAULT_GOAL := help
SAMPLE ?= data/samples/geo_01.png
API ?= http://localhost:8080

.PHONY: help install download vlm vlm-stop vlm-logs api dev test smoke check-format eval-data eval sft-data sft-images solve health

help:  ## list targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-13s %s\n", $$1, $$2}'

install:  ## create the venv and install dependencies
	uv sync

download:  ## fetch Qwen2.5-VL-3B weights into /data/hf-cache (idempotent)
	scripts/serve_vlm.sh download

vlm:  ## start vLLM on :8001 (~10.3GB VRAM; stop the 14B server first)
	scripts/serve_vlm.sh start

vlm-stop:  ## stop vLLM and free the GPU
	scripts/serve_vlm.sh stop

vlm-logs:  ## follow vLLM logs
	scripts/serve_vlm.sh logs

api:  ## run the API (host/port from configs/inference.yaml)
	uv run python -m main

dev:  ## run the API with auto-reload
	uv run python -m main --reload

test:  ## unit tests (no GPU needed)
	uv run pytest -q

smoke:  ## solve one image via the CLI (SAMPLE=path)
	uv run python -m cli $(SAMPLE) --brief

check-format:  ## run the prompt on data/samples, report format/answers
	uv run python scripts/check_format.py

eval-data:  ## download the ViExam math eval set into data/eval (images are not in git)
	uv run python scripts/build_eval_set.py

eval:  ## score the solver on data/eval (CONFIG=base_no_ocr LIMIT=40 MAX_SIDE=1536); resumable
	uv run python -m evaluation --config $(or $(CONFIG),base_no_ocr) $(if $(LIMIT),--limit $(LIMIT)) $(if $(MAX_SIDE),--max-side $(MAX_SIDE))

sft-data:  ## build the SFT splits into data/sft (Task 4.1)
	uv run --group sft python scripts/build_sft_data.py

sft-images:  ## render the SFT problems as exam-style images (Task 4.3; SAMPLE=20 to try a few)
	uv run python scripts/render_problems.py $(if $(SAMPLE),--sample $(SAMPLE) --out results/render_sample)

health:  ## query the running API
	@curl -s $(API)/health; echo

solve:  ## POST SAMPLE to the running API
	@curl -s -F image=@$(SAMPLE) $(API)/v1/solve | uv run python -m json.tool
