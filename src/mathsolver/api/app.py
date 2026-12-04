"""FastAPI service wrapping SolverPipeline.

Run: uv run uvicorn mathsolver.api.app:create_app --factory --host 0.0.0.0 --port 8080
"""
from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse

from mathsolver import __version__
from mathsolver.api.schemas import HealthResponse, InfoResponse
from mathsolver.config import Settings, get_settings
from mathsolver.pipeline import OCREngine, SolverPipeline
from mathsolver.prompts import PROMPT_VERSION
from mathsolver.schemas import SolveResult
from mathsolver.vlm.client import VLMClient


def create_app(
    settings: Settings | None = None,
    client: VLMClient | None = None,
    ocr: OCREngine | None = None,
) -> FastAPI:
    """App factory. Tests inject a client backed by a fake server; production builds its own."""
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Heavy objects are created once per process, not per request.
        vlm = client or VLMClient(settings.vlm)
        app.state.settings = settings
        app.state.client = vlm
        app.state.ocr = ocr
        app.state.pipeline = SolverPipeline(settings, vlm, ocr)
        yield
        if client is None:
            await vlm.aclose()

    app = FastAPI(
        title="Multimodal Math Solver",
        version=__version__,
        description="Photo of a math problem -> step-by-step solution with a \\boxed{} answer.",
        lifespan=lifespan,
    )

    @app.post("/v1/solve", response_model=SolveResult, tags=["solve"])
    async def solve(
        request: Request,
        image: Annotated[UploadFile, File(description="Photo or scan of the problem (PNG/JPEG/WebP)")],
        use_ocr: Annotated[bool, Form(description="Add OCR hints if an OCR engine is configured")] = True,
    ) -> SolveResult:
        data = await image.read()
        return await request.app.state.pipeline.solve(data, use_ocr=use_ocr)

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
