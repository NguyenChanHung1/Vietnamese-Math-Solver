#!/usr/bin/env bash
# Task 1.1: serve Qwen2.5-VL-3B-Instruct via vLLM (OpenAI-compatible) on port 8001.
# Reuses the vllm/vllm-openai image + HF cache already used by the Irminsul 14B server.
# The GPU (16GB) cannot hold both models: stop the 14B container first.
#
# Usage: scripts/serve_vlm.sh [download|start|stop|logs]   (env overrides: MODEL, PORT, GPU_UTIL, MAX_LEN)
# Run `download` first: `start` serves offline (HF_HUB_OFFLINE=1) so it never stalls on a download.
# Put HF_TOKEN in .env (gitignored) or export it; it is passed through to the container if set.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f .env ] && set -a && . ./.env && set +a

NAME=mathsolver-vlm
IMAGE=${IMAGE:-vllm/vllm-openai:v0.34.0}
MODEL=${MODEL:-Qwen/Qwen2.5-VL-3B-Instruct}
SERVED_NAME=${SERVED_NAME:-Qwen2.5-VL-3B-Instruct}
PORT=${PORT:-8001}
GPU_UTIL=${GPU_UTIL:-0.75}   # leave headroom for desktop/OCR
MAX_LEN=${MAX_LEN:-8192}
MAX_SEQS=${MAX_SEQS:-4}     # serving: keep = api.max_concurrency; batch eval: MAX_SEQS=16 (decode is bandwidth-bound)
HF_CACHE=${HF_CACHE:-/data/hf-cache}

case "${1:-start}" in
  download)
    # Pre-fetch weights with plain HTTP (Xet transfers stalled repeatedly on this network).
    # Idempotent: files already in the cache are skipped (only metadata is checked, ~1s).
    # The loop retries on network errors.
    docker rm -f "$NAME-dl" >/dev/null 2>&1 || true
    docker run --rm --name "$NAME-dl" --entrypoint bash \
      -v "$HF_CACHE:/root/.cache/huggingface" \
      -e HF_HUB_DISABLE_XET=1 -e HF_HUB_DOWNLOAD_TIMEOUT=60 ${HF_TOKEN:+-e HF_TOKEN} \
      "$IMAGE" -c "for i in 1 2 3 4 5 6 7 8 9 10; do hf download '$MODEL' && exit 0; echo \"retry \$i\"; sleep 5; done; exit 1"
    ;;
  start)
    docker rm -f "$NAME" >/dev/null 2>&1 || true
    docker run -d --name "$NAME" --gpus all --ipc=host \
      -p "$PORT:$PORT" \
      -v "$HF_CACHE:/root/.cache/huggingface" \
      ${HF_TOKEN:+-e HF_TOKEN} \
      -e HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" \
      "$IMAGE" \
      --model "$MODEL" \
      --served-model-name "$SERVED_NAME" \
      --port "$PORT" \
      --max-model-len "$MAX_LEN" \
      --gpu-memory-utilization "$GPU_UTIL" \
      --max-num-seqs "$MAX_SEQS" \
      --limit-mm-per-prompt '{"image": 1}'
    echo "Started $NAME on :$PORT — follow with: $0 logs"
    ;;
  stop) docker rm -f "$NAME" ;;
  logs) docker logs -f "$NAME" ;;
  *) echo "usage: $0 [download|start|stop|logs]"; exit 1 ;;
esac
