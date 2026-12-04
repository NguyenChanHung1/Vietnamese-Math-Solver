"""SolverPipeline against a fake VLM server; checks the output contract end to end."""
import io
import json

import httpx
import pytest
from services.prompts import PROMPT_VERSION
from PIL import Image

from core.config import Settings, VLMConfig
from services.solver import SolverPipeline
from services.preprocess import ImageDecodeError
from services.vlm_client import VLMClient, VLMUnavailable

GOOD = "<problem>Tính $2+3$</problem>\n<think>2+3=5</think>\n1. Ta có $2 + 3 = 5$.\n\\boxed{5}"


def _png(size=(2000, 1000)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, "white").save(buf, format="PNG")
    return buf.getvalue()


def _pipeline(text=GOOD, finish="stop", seen=None, ocr=None, handler=None) -> SolverPipeline:
    def default(req):
        if seen is not None:
            seen.append(json.loads(req.content))
        return httpx.Response(200, json={
            "id": "x", "object": "chat.completion", "created": 0, "model": "Qwen2.5-VL-3B-Instruct",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish}],
            "usage": {"prompt_tokens": 900, "completion_tokens": 40, "total_tokens": 940},
        })

    settings = Settings(vlm=VLMConfig(base_url="http://fake/v1", max_retries=0))
    client = VLMClient(settings.vlm, http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler or default)))
    return SolverPipeline(settings, client, ocr=ocr)


class FakeOCR:
    name = "fake"

    def extract(self, image):
        return [r"2+3"]


async def test_contract_fields_and_values():
    seen = []
    r = await _pipeline(seen=seen).solve(_png(), request_id="req1")
    assert r.request_id == "req1"
    assert (r.problem, r.final_answer, r.format_ok) == ("Tính $2+3$", "5", True)
    assert r.steps == ["1. Ta có $2 + 3 = 5$."]
    assert r.ocr is None and r.timing.ocr_ms == 0
    assert r.usage.prompt_tokens == 900
    assert r.model.prompt_version == PROMPT_VERSION
    assert r.timing.total_ms >= r.timing.vlm_ms
    # the image sent to the model was downscaled to max_side
    url = seen[0]["messages"][1]["content"][0]["image_url"]["url"]
    import base64
    sent = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
    assert max(sent.size) == 1024
    json.loads(r.model_dump_json())  # serialisable


async def test_ocr_used_only_when_enabled():
    seen = []
    r = await _pipeline(seen=seen, ocr=FakeOCR()).solve(_png(), use_ocr=True)
    assert r.ocr.engine == "fake" and r.ocr.latex_blocks == ["2+3"]
    assert len(seen[0]["messages"][1]["content"]) == 3  # image, OCR hint, instruction

    seen.clear()
    r = await _pipeline(seen=seen, ocr=FakeOCR()).solve(_png(), use_ocr=False)
    assert r.ocr is None
    assert len(seen[0]["messages"][1]["content"]) == 2


async def test_truncated_generation_is_flagged():
    r = await _pipeline(text="<problem>p</problem><think>looping...", finish="length").solve(_png())
    assert r.truncated and not r.format_ok
    assert "generation hit max_tokens" in r.issues
    assert r.final_answer is None


async def test_bad_image_and_server_down_raise():
    with pytest.raises(ImageDecodeError):
        await _pipeline().solve(b"not an image")

    def down(req):
        raise httpx.ConnectError("refused")

    with pytest.raises(VLMUnavailable):
        await _pipeline(handler=down).solve(_png())
