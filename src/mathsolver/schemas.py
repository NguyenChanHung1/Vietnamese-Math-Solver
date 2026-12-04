"""Output contract shared by the pipeline, the CLI and the API (plan: "Output contract")."""
from __future__ import annotations

from pydantic import BaseModel, Field


class OCRInfo(BaseModel):
    engine: str
    latex_blocks: list[str]
    latency_ms: float


class Timing(BaseModel):
    preprocess_ms: float
    ocr_ms: float = 0.0
    vlm_ms: float
    total_ms: float


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int


class ModelInfo(BaseModel):
    name: str
    adapter: str | None
    prompt_version: str


class SolveResult(BaseModel):
    request_id: str
    problem: str | None = Field(description="The problem as transcribed by the model")
    think: str | None
    steps: list[str]
    final_answer: str | None
    answer_parsed: bool
    format_ok: bool
    issues: list[str]
    truncated: bool = Field(description="Generation hit max_tokens")
    raw_output: str
    ocr: OCRInfo | None
    timing: Timing
    usage: Usage
    model: ModelInfo
