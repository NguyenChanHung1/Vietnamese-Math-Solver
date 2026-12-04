"""Phase 0.2 sanity check: deps import, GPU memory, and vLLM endpoint(s) reachable.

Usage: uv run python scripts/check_env.py [--url http://localhost:8001/v1]
"""
import argparse
import shutil
import subprocess
import sys

import httpx


def check_imports() -> bool:
    ok = True
    for mod in ["fastapi", "uvicorn", "openai", "PIL", "pydantic_settings", "yaml"]:
        try:
            __import__(mod)
            print(f"[ok]   import {mod}")
        except ImportError as e:
            print(f"[FAIL] import {mod}: {e}")
            ok = False
    return ok


def check_gpu() -> None:
    if not shutil.which("nvidia-smi"):
        print("[warn] nvidia-smi not found")
        return
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader"],
        capture_output=True, text=True,
    ).stdout.strip()
    print(f"[info] GPU: {out}")


def check_vllm(url: str) -> bool:
    try:
        r = httpx.get(f"{url.rstrip('/')}/models", timeout=5)
        r.raise_for_status()
        models = [m["id"] for m in r.json()["data"]]
        print(f"[ok]   vLLM at {url}: {models}")
        return True
    except Exception as e:  # noqa: BLE001
        print(f"[warn] vLLM at {url} not reachable: {type(e).__name__}")
        return False


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--url", action="append", default=None)
    args = p.parse_args()
    urls = args.url or ["http://localhost:8000/v1", "http://localhost:8001/v1"]
    ok = check_imports()
    check_gpu()
    for u in urls:
        check_vllm(u)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
