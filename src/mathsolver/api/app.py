"""FastAPI service wrapping SolverPipeline.

Run: uv run uvicorn mathsolver.api.app:create_app --factory --host 0.0.0.0 --port 8080
"""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse

from mathsolver import __version__
from mathsolver.api.errors import APIError, register_error_handlers
from mathsolver.api.observability import RequestContextMiddleware, log_event, setup_logging
from mathsolver.api.schemas import HealthResponse, InfoResponse
from mathsolver.config import Settings, get_settings
from mathsolver.pipeline import OCREngine, SolverPipeline
from mathsolver.prompts import PROMPT_VERSION
from mathsolver.schemas import SolveResult
from mathsolver.vlm.client import VLMClient

# Declared types we accept. octet-stream is allowed because some mobile uploaders send it;
# the bytes are then validated by actually decoding them (400 invalid_image if they are not an image).
ALLOWED_TYPES = {"image/png", "image/jpeg", "image/jpg", "image/webp", "image/bmp", "application/octet-stream"}


async def read_upload(image: UploadFile, max_bytes: int) -> bytes:
    content_type = (image.content_type or "application/octet-stream").split(";")[0].strip().lower()
    if content_type not in ALLOWED_TYPES:
        raise APIError(415, "unsupported_type",
                       f"Unsupported content type {content_type!r}; send PNG, JPEG, WebP or BMP.")
    data = await image.read(max_bytes + 1)  # never hold more than the limit + 1 byte
    if len(data) > max_bytes:
        raise APIError(413, "file_too_large", f"Image exceeds {max_bytes // (1024 * 1024)} MB.")
    if not data:
        raise APIError(400, "invalid_image", "Empty file.")
    return data


@asynccontextmanager
async def acquire_slot(slots: asyncio.Semaphore, timeout_s: float) -> AsyncIterator[None]:
    try:
        await asyncio.wait_for(slots.acquire(), timeout=timeout_s)
    except TimeoutError:
        raise APIError(503, "server_busy", "Too many requests in progress, try again shortly.",
                       headers={"Retry-After": "5"}) from None
    try:
        yield
    finally:
        slots.release()


def create_app(
    settings: Settings | None = None,
    client: VLMClient | None = None,
    ocr: OCREngine | None = None,
) -> FastAPI:
    """App factory. Tests inject a client backed by a fake server; production builds its own."""
    settings = settings or get_settings()
    setup_logging(settings.api.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Heavy objects are created once per process, not per request.
        vlm = client or VLMClient(settings.vlm)
        app.state.settings = settings
        app.state.client = vlm
        app.state.ocr = ocr
        app.state.pipeline = SolverPipeline(settings, vlm, ocr)
        # Bounds solves in flight: each holds a decoded image and a vLLM sequence slot.
        app.state.slots = asyncio.Semaphore(settings.api.max_concurrency)
        log_event("startup", model=settings.vlm.request_model, vlm_url=settings.vlm.base_url,
                  ocr=ocr.name if ocr else None, max_concurrency=settings.api.max_concurrency)
        yield
        if client is None:
            await vlm.aclose()

    app = FastAPI(
        title="Multimodal Math Solver",
        version=__version__,
        description="Photo of a math problem -> step-by-step solution with a \\boxed{} answer.",
        lifespan=lifespan,
    )
    register_error_handlers(app)
    app.add_middleware(RequestContextMiddleware)

    error_responses = {
        400: {"description": "invalid_image"}, 413: {"description": "file_too_large"},
        415: {"description": "unsupported_type"}, 422: {"description": "validation_error"},
        502: {"description": "vlm_error"}, 503: {"description": "vlm_unavailable / server_busy"},
    }

    @app.post("/v1/solve", response_model=SolveResult, tags=["solve"], responses=error_responses)
    async def solve(
        request: Request,
        image: Annotated[UploadFile, File(description="Photo or scan of the problem (PNG/JPEG/WebP)")],
        use_ocr: Annotated[bool, Form(description="Add OCR hints if an OCR engine is configured")] = True,
    ) -> SolveResult:
        st = request.app.state
        data = await read_upload(image, st.settings.api.max_upload_mb * 1024 * 1024)
        async with acquire_slot(st.slots, st.settings.api.queue_timeout_s):
            result = await st.pipeline.solve(data, use_ocr=use_ocr, request_id=request.state.request_id)
        log_event("solve", format_ok=result.format_ok, answer_parsed=result.answer_parsed,
                  truncated=result.truncated, issues=result.issues, **result.timing.model_dump(),
                  **result.usage.model_dump())
        return result

    @app.get("/health", response_model=HealthResponse, tags=["ops"])
    async def health(request: Request) -> JSONResponse:
        vlm_ok = await request.app.state.client.health()
        body = HealthResponse(
            status="ok" if vlm_ok else "degraded",
            vlm=vlm_ok,
            ocr=request.app.state.ocr.name if request.app.state.ocr else None,
        )
        return JSONResponse(body.model_dump(), status_code=200 if vlm_ok else 503)

    @app.get("/v1/info", response_model=InfoResponse, tags=["ops"])
    async def info(request: Request) -> InfoResponse:
        s: Settings = request.app.state.settings
        return InfoResponse(
            version=__version__,
            model=s.vlm.model,
            adapter=s.vlm.adapter,
            prompt_version=PROMPT_VERSION,
            ocr_engine=request.app.state.ocr.name if request.app.state.ocr else None,
            max_side=s.preprocess.max_side,
            max_upload_mb=s.api.max_upload_mb,
        )

    return app
