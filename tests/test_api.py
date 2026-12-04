import pytest
from fastapi.testclient import TestClient

from conftest import FakeVLM, png_bytes
from mathsolver.api.app import create_app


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
    assert body["model"]["prompt_version"] == "v4"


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
    assert info["prompt_version"] == "v4"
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
