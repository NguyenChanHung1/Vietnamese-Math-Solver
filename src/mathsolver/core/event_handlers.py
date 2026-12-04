"""Startup / shutdown: build the heavy objects once per process and put them on app.state."""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager

from fastapi import FastAPI

from mathsolver.core.config import Settings
from mathsolver.core.observability import log_event
from mathsolver.services.solver import OCREngine, SolverPipeline
from mathsolver.services.vlm_client import VLMClient


def build_lifespan(
    settings: Settings,
    client: VLMClient | None = None,
    ocr: OCREngine | None = None,
) -> Callable[[FastAPI], AbstractAsyncContextManager[None]]:
    """client/ocr are injectable for tests; when client is None it is created and closed here."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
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
        log_event("shutdown")

    return lifespan
