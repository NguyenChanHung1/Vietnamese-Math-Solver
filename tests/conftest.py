"""Shared fakes: an OpenAI-compatible VLM server built on httpx.MockTransport."""
import asyncio
import io
import json

import httpx
import pytest
from PIL import Image

from mathsolver.core.config import Settings, VLMConfig
from mathsolver.services.vlm_client import VLMClient

GOOD_OUTPUT = "<problem>Tính $2+3$</problem>\n<think>2+3=5</think>\n1. Ta có $2 + 3 = 5$.\n\\boxed{5}"
MODEL = "Qwen2.5-VL-3B-Instruct"


class FakeVLM:
    """Configurable fake server. Records request bodies in .requests."""

    def __init__(self, text: str = GOOD_OUTPUT, finish: str = "stop", up: bool = True, status: int = 200,
                 delay_s: float = 0.0):
        self.text, self.finish, self.up, self.status, self.delay_s = text, finish, up, status, delay_s
        self.requests: list[dict] = []

    async def handler(self, req: httpx.Request) -> httpx.Response:
        if self.delay_s and not req.url.path.endswith("/models"):
            await asyncio.sleep(self.delay_s)
        if not self.up:
            raise httpx.ConnectError("refused")
        if req.url.path.endswith("/models"):
            return httpx.Response(200, json={"object": "list", "data": [
                {"id": MODEL, "object": "model", "created": 0, "owned_by": "vllm"}]})
        body = json.loads(req.content)
        self.requests.append(body)
        if self.status != 200:
            return httpx.Response(self.status, json={"error": {"message": "boom"}})
        if body.get("stream"):
            chunks = [self.text[i:i + 8] for i in range(0, len(self.text), 8)]
            sse = "".join(
                "data: " + json.dumps({"id": "x", "object": "chat.completion.chunk", "created": 0, "model": MODEL,
                                       "choices": [{"index": 0, "delta": {"content": c}, "finish_reason": None}]}) + "\n\n"
                for c in chunks
            ) + "data: " + json.dumps({"id": "x", "object": "chat.completion.chunk", "created": 0, "model": MODEL,
                                       "choices": [{"index": 0, "delta": {}, "finish_reason": self.finish}],
                                       "usage": {"prompt_tokens": 900, "completion_tokens": 40, "total_tokens": 940}}) \
              + "\n\ndata: [DONE]\n\n"
            return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json={
            "id": "x", "object": "chat.completion", "created": 0, "model": MODEL,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": self.text}, "finish_reason": self.finish}],
            "usage": {"prompt_tokens": 900, "completion_tokens": 40, "total_tokens": 940},
        })

    def client(self, settings: Settings) -> VLMClient:
        return VLMClient(settings.vlm, http_client=httpx.AsyncClient(transport=httpx.MockTransport(self.handler)))


@pytest.fixture
def settings() -> Settings:
    return Settings(vlm=VLMConfig(base_url="http://fake/v1", max_retries=0))


@pytest.fixture
def fake_vlm() -> FakeVLM:
    return FakeVLM()


def png_bytes(size=(800, 600), fmt="PNG") -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, "white").save(buf, format=fmt)
    return buf.getvalue()
