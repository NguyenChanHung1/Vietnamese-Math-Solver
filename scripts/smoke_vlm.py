"""Task 1.1 smoke test: send one sample image to the VLM server, print answer + speed.

Usage: uv run python scripts/smoke_vlm.py data/samples/geo_01.png [--url http://localhost:8001/v1]
"""
import argparse
import base64
import time
from pathlib import Path

from openai import OpenAI

PROMPT = (
    "Solve the math problem in the image. Think step by step, "
    "then put the final answer inside \\boxed{}."
)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("image")
    p.add_argument("--url", default="http://localhost:8001/v1")
    p.add_argument("--model", default="Qwen2.5-VL-3B-Instruct")
    a = p.parse_args()

    b64 = base64.b64encode(Path(a.image).read_bytes()).decode()
    client = OpenAI(base_url=a.url, api_key="EMPTY")
    t0 = time.perf_counter()
    r = client.chat.completions.create(
        model=a.model,
        temperature=0,
        max_tokens=1024,
        messages=[{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            {"type": "text", "text": PROMPT},
        ]}],
    )
    dt = time.perf_counter() - t0
    u = r.usage
    print(r.choices[0].message.content)
    print(f"\n--- {dt:.2f}s | prompt {u.prompt_tokens} tok | completion {u.completion_tokens} tok "
          f"| {u.completion_tokens / dt:.1f} tok/s (end-to-end)")


if __name__ == "__main__":
    main()
