"""API-only response models (the solve contract lives in mathsolver.models.solve)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    vlm: bool
    ocr: str | None


class InfoResponse(BaseModel):
    version: str
    model: str
    adapter: str | None
    prompt_version: str
    ocr_engine: str | None
    max_side: int
    max_upload_mb: int
