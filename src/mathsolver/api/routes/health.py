"""Operational endpoints: liveness of the model server and service info."""
from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from mathsolver import __version__
from mathsolver.core.config import Settings
from mathsolver.models.health import HealthResponse, InfoResponse
from mathsolver.services.prompts import PROMPT_VERSION

router = APIRouter(tags=["ops"])


@router.get("/health", response_model=HealthResponse, responses={503: {"description": "VLM not serving"}})
async def health(request: Request) -> JSONResponse:
    st = request.app.state
    vlm_ok = await st.client.health()
    body = HealthResponse(status="ok" if vlm_ok else "degraded", vlm=vlm_ok, ocr=st.ocr.name if st.ocr else None)
    return JSONResponse(body.model_dump(), status_code=200 if vlm_ok else 503)


@router.get("/v1/info", response_model=InfoResponse)
async def info(request: Request) -> InfoResponse:
    st = request.app.state
    s: Settings = st.settings
    return InfoResponse(
        version=__version__,
        model=s.vlm.model,
        adapter=s.vlm.adapter,
        prompt_version=PROMPT_VERSION,
        ocr_engine=st.ocr.name if st.ocr else None,
        max_side=s.preprocess.max_side,
        max_upload_mb=s.api.max_upload_mb,
    )
