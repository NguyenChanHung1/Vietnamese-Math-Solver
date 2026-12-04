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
