import pytest
from services.prompts import PROMPT_VERSION
from fastapi.testclient import TestClient

from conftest import FakeVLM, png_bytes
from main import create_app


@pytest.fixture
def make_client(settings):
    def _make(fake: FakeVLM | None = None, ocr=None) -> TestClient:
        fake = fake or FakeVLM()
        return TestClient(create_app(settings, client=fake.client(settings), ocr=ocr))
    return _make


class FakeOCR:
    name = "fake-ocr"

    def extract(self, image):
        return ["2+3"]


def test_solve_returns_contract(make_client):
    with make_client() as c:
        r = c.post("/v1/solve", files={"image": ("p.png", png_bytes(), "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert body["final_answer"] == "5"
    assert body["format_ok"] is True
    assert body["problem"] == "Tính $2+3$"
    assert body["model"]["prompt_version"] == PROMPT_VERSION


def test_use_ocr_form_field(make_client):
    fake = FakeVLM()
    with make_client(fake, ocr=FakeOCR()) as c:
        on = c.post("/v1/solve", files={"image": ("p.png", png_bytes(), "image/png")}).json()
        off = c.post("/v1/solve", files={"image": ("p.png", png_bytes(), "image/png")},
                     data={"use_ocr": "false"}).json()
    assert on["ocr"]["engine"] == "fake-ocr"
    assert off["ocr"] is None
    assert [len(r["messages"][1]["content"]) for r in fake.requests] == [3, 2]


def test_health_ok_and_degraded(make_client):
    with make_client() as c:
        r = c.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok", "vlm": True, "ocr": None}

    with make_client(FakeVLM(up=False)) as c:
        r = c.get("/health")
    assert r.status_code == 503 and r.json()["status"] == "degraded"


def test_info(make_client):
    with make_client(ocr=FakeOCR()) as c:
        info = c.get("/v1/info").json()
    assert info["model"] == "Qwen2.5-VL-3B-Instruct"
    assert info["prompt_version"] == PROMPT_VERSION
    assert info["ocr_engine"] == "fake-ocr"
    assert info["max_side"] == 1024


def test_openapi_docs_available(make_client):
    with make_client() as c:
        assert c.get("/docs").status_code == 200
        assert "/v1/solve" in c.get("/openapi.json").json()["paths"]


# ---------- task 2.2: validation and error mapping ----------

def _post(c, data: bytes, ctype="image/png", name="p.png", **form):
    return c.post("/v1/solve", files={"image": (name, data, ctype)}, data=form)


def test_too_large_413(settings, make_client):
    settings.api.max_upload_mb = 1
    with make_client() as c:
        r = _post(c, b"\x00" * (1024 * 1024 + 1))
    assert r.status_code == 413
    assert r.json()["error"]["code"] == "file_too_large"


@pytest.mark.parametrize("ctype", ["application/pdf", "text/plain", "image/heic"])
def test_unsupported_type_415(make_client, ctype):
    with make_client() as c:
        r = _post(c, png_bytes(), ctype=ctype)
    assert r.status_code == 415 and r.json()["error"]["code"] == "unsupported_type"


def test_octet_stream_accepted_if_bytes_are_an_image(make_client):
    with make_client() as c:
        assert _post(c, png_bytes(fmt="JPEG"), ctype="application/octet-stream").status_code == 200


@pytest.mark.parametrize("data", [b"", b"definitely not an image"])
def test_invalid_image_400(make_client, data):
    with make_client() as c:
        r = _post(c, data)
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_image"


def test_missing_image_422(make_client):
    with make_client() as c:
        r = c.post("/v1/solve", data={"use_ocr": "true"})
    assert r.status_code == 422 and r.json()["error"]["code"] == "validation_error"


def test_vlm_down_503_with_retry_after(make_client):
    with make_client(FakeVLM(up=False)) as c:
        r = _post(c, png_bytes())
    assert r.status_code == 503
    assert r.json()["error"]["code"] == "vlm_unavailable"
    assert r.headers["retry-after"] == "10"


def test_vlm_rejects_502(make_client):
    with make_client(FakeVLM(status=400)) as c:
        r = _post(c, png_bytes())
    assert r.status_code == 502 and r.json()["error"]["code"] == "vlm_error"


# ---------- task 2.3: request ids, logging, concurrency limit ----------

import asyncio  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402

import httpx  # noqa: E402

from core.observability import JSONFormatter, request_id_var  # noqa: E402


def test_request_id_in_header_body_and_errors(make_client):
    with make_client() as c:
        ok = _post(c, png_bytes())
        err = _post(c, b"junk")
        mine = c.get("/health", headers={"X-Request-ID": "mobile-abc_123"})
        evil = c.get("/health", headers={"X-Request-ID": "x" * 100 + "<script>"})
    assert ok.headers["x-request-id"] == ok.json()["request_id"]
    assert err.json()["request_id"] == err.headers["x-request-id"]
    assert mine.headers["x-request-id"] == "mobile-abc_123"  # client id kept for correlation
    assert evil.headers["x-request-id"] != "x" * 100 + "<script>"  # unsafe id replaced


def test_json_log_line_carries_request_id_and_fields():
    token = request_id_var.set("rid42")
    try:
        rec = logging.LogRecord("mathsolver", logging.INFO, __file__, 1, "solve", None, None)
        rec.fields = {"vlm_ms": 6200.5, "format_ok": True}
        line = json.loads(JSONFormatter().format(rec))
    finally:
        request_id_var.reset(token)
    assert line["event"] == "solve" and line["request_id"] == "rid42"
    assert line["vlm_ms"] == 6200.5 and line["format_ok"] is True


async def test_concurrency_limit_queues_then_rejects(settings):
    settings.api.max_concurrency = 1
    settings.api.queue_timeout_s = 0.2
    fake = FakeVLM(delay_s=0.5)
    app = create_app(settings, client=fake.client(settings))
    files = {"image": ("p.png", png_bytes(), "image/png")}
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://api") as c:
            r1, r2 = await asyncio.gather(c.post("/v1/solve", files=files), c.post("/v1/solve", files=files))
    codes = sorted([r1.status_code, r2.status_code])
    assert codes == [200, 503]
    busy = r1 if r1.status_code == 503 else r2
    assert busy.json()["error"]["code"] == "server_busy"
    assert busy.headers["retry-after"] == "5"


async def test_queued_request_waits_for_slot(settings):
    settings.api.max_concurrency = 1
    settings.api.queue_timeout_s = 5
    app = create_app(settings, client=FakeVLM(delay_s=0.2).client(settings))
    files = {"image": ("p.png", png_bytes(), "image/png")}
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://api") as c:
            rs = await asyncio.gather(*[c.post("/v1/solve", files=files) for _ in range(3)])
    assert [r.status_code for r in rs] == [200, 200, 200]


# ---------- task 2.4: SSE streaming ----------

def _sse_events(text: str) -> list[tuple[str, dict]]:
    events = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


def _stream(c, data: bytes, **form):
    return c.post("/v1/solve/stream", files={"image": ("p.png", data, "image/png")}, data=form)


def test_stream_event_sequence_and_final_result(make_client):
    with make_client() as c:
        r = _stream(c, png_bytes())
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    ev = _sse_events(r.text)
    kinds = [k for k, _ in ev]
    assert kinds[0] == "meta" and kinds[-1] == "done" and set(kinds[1:-1]) == {"delta"}
    assert ev[0][1]["request_id"] == r.headers["x-request-id"] == ev[-1][1]["request_id"]

    by_section = {}
    for _, d in ev[1:-1]:
        by_section[d["section"]] = by_section.get(d["section"], "") + d["text"]
    assert by_section["problem"] == "Tính $2+3$"
    assert by_section["think"] == "2+3=5"
    assert by_section["solution"].strip() == "1. Ta có $2 + 3 = 5$.\n\\boxed{5}"

    done = ev[-1][1]
    assert done["final_answer"] == "5" and done["format_ok"] is True
    assert done["usage"]["completion_tokens"] == 40


def test_stream_rejects_bad_upload_before_streaming(make_client):
    with make_client() as c:
        r = _stream(c, b"junk")
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_image"


def test_stream_vlm_down_sends_error_event(make_client):
    with make_client(FakeVLM(up=False)) as c:
        r = _stream(c, png_bytes())
    assert r.status_code == 200  # headers were already sent
    ev = _sse_events(r.text)
    assert [k for k, _ in ev] == ["meta", "error"]
    assert ev[-1][1]["error"]["code"] == "vlm_unavailable"


def test_stream_releases_slot(settings, make_client):
    settings.api.max_concurrency = 1
    settings.api.queue_timeout_s = 0.2
    with make_client() as c:
        statuses = [_stream(c, png_bytes()).status_code for _ in range(3)]
        bad = _stream(c, b"junk").status_code  # failed prepare must release too
        after = _post(c, png_bytes()).status_code
    assert statuses == [200, 200, 200] and bad == 400 and after == 200
