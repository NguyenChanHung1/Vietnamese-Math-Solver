"""VLMClient tests against a fake OpenAI-compatible server (httpx.MockTransport)."""
import json

import httpx
import pytest

from mathsolver.config import SamplingConfig, VLMConfig
from mathsolver.vlm.client import VLMClient, VLMError, VLMUnavailable


def _cfg(**kw) -> VLMConfig:
    return VLMConfig(base_url="http://fake/v1", max_retries=0, timeout_s=5, **kw)


def _completion(text="ok \\boxed{1}", finish="stop", model="Qwen2.5-VL-3B-Instruct"):
    return {
        "id": "x", "object": "chat.completion", "created": 0, "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 7, "total_tokens": 107},
    }


def _client(handler, cfg=None) -> VLMClient:
    return VLMClient(cfg or _cfg(), http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))


async def test_generate_sends_model_and_sampling_and_parses_usage():
    seen = {}

    def handler(req: httpx.Request):
        seen.update(json.loads(req.content))
        return httpx.Response(200, json=_completion())

    c = _client(handler, _cfg(sampling=SamplingConfig(temperature=0.0, max_tokens=512)))
    r = await c.generate([{"role": "user", "content": "hi"}], max_tokens=64)
    assert seen["model"] == "Qwen2.5-VL-3B-Instruct"
    assert seen["temperature"] == 0.0
    assert seen["max_tokens"] == 64  # per-call override beats config
    assert r.text == "ok \\boxed{1}"
    assert (r.prompt_tokens, r.completion_tokens) == (100, 7)
    assert not r.truncated
    assert r.latency_ms >= 0


async def test_adapter_is_sent_as_model_id():
    seen = {}

    def handler(req):
        seen.update(json.loads(req.content))
        return httpx.Response(200, json=_completion(model="sft-v1"))

    await _client(handler, _cfg(adapter="sft-v1")).generate([{"role": "user", "content": "hi"}])
    assert seen["model"] == "sft-v1"


async def test_truncated_flag():
    c = _client(lambda req: httpx.Response(200, json=_completion(finish="length")))
    assert (await c.generate([{"role": "user", "content": "hi"}])).truncated


async def test_connection_error_maps_to_unavailable():
    def handler(req):
        raise httpx.ConnectError("refused")

    with pytest.raises(VLMUnavailable):
        await _client(handler).generate([{"role": "user", "content": "hi"}])


async def test_5xx_maps_to_unavailable_and_4xx_to_error():
    with pytest.raises(VLMUnavailable):
        await _client(lambda r: httpx.Response(503, json={"error": "busy"})).generate([])
    with pytest.raises(VLMError) as ei:
        await _client(lambda r: httpx.Response(400, json={"error": "too long"})).generate([])
    assert not isinstance(ei.value, VLMUnavailable)


async def test_health():
    models = {"object": "list", "data": [{"id": "Qwen2.5-VL-3B-Instruct", "object": "model", "created": 0, "owned_by": "vllm"}]}
    assert await _client(lambda r: httpx.Response(200, json=models)).health()
    assert not await _client(lambda r: httpx.Response(200, json=models), _cfg(model="other")).health()

    def down(req):
        raise httpx.ConnectError("refused")

    assert not await _client(down).health()


async def test_stream_yields_deltas():
    def chunk(text):
        return {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "m",
                "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}]}

    body = "".join(f"data: {json.dumps(chunk(t))}\n\n" for t in ["Hel", "lo"]) + "data: [DONE]\n\n"
    c = _client(lambda r: httpx.Response(200, text=body, headers={"content-type": "text/event-stream"}))
    assert [d async for d in c.stream([{"role": "user", "content": "hi"}])] == ["Hel", "lo"]
