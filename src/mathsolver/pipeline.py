"""Task 1.7: image bytes -> SolveResult (preprocess -> optional OCR -> VLM -> parse)."""
from __future__ import annotations

import asyncio
import time
import uuid
from typing import Protocol

from PIL import Image

from mathsolver.config import Settings
from mathsolver.parser import parse_solution
from mathsolver.preprocess import prepare_image
from mathsolver.prompts import PROMPT_VERSION, build_messages
from mathsolver.schemas import ModelInfo, OCRInfo, SolveResult, Timing, Usage
from mathsolver.vlm.client import VLMClient


class OCREngine(Protocol):
    """Implemented by the OCR backends of task 1.3. Must be safe to call from a worker thread."""

    name: str

    def extract(self, image: Image.Image) -> list[str]:
        """Return LaTeX blocks found in the image."""
        ...


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 1)


class SolverPipeline:
    def __init__(self, settings: Settings, client: VLMClient, ocr: OCREngine | None = None):
        self.settings = settings
        self.client = client
        self.ocr = ocr

    async def solve(self, image_bytes: bytes, use_ocr: bool = True, request_id: str | None = None) -> SolveResult:
        """Raises ImageDecodeError (bad upload) or VLMError/VLMUnavailable (server side)."""
        request_id = request_id or uuid.uuid4().hex[:12]
        t_total = time.perf_counter()
        pp = self.settings.preprocess

        t0 = time.perf_counter()
        # PIL decode/resize/PNG encode are CPU-bound: keep them off the event loop.
        image = await asyncio.to_thread(prepare_image, image_bytes, pp.max_side, pp.min_side)
        preprocess_ms = _ms(t0)

        ocr_info = None
        if use_ocr and self.ocr is not None:
            t0 = time.perf_counter()
            blocks = await asyncio.to_thread(self.ocr.extract, image.image)
            ocr_info = OCRInfo(engine=self.ocr.name, latex_blocks=blocks, latency_ms=_ms(t0))

        messages = build_messages(image.data_url, ocr_latex=ocr_info.latex_blocks if ocr_info else None)
        resp = await self.client.generate(messages)
        parsed = parse_solution(resp.text)

        issues = list(parsed.issues)
        if resp.truncated:
            issues.append("generation hit max_tokens")

        return SolveResult(
            request_id=request_id,
            problem=parsed.problem,
            think=parsed.think,
            steps=parsed.steps,
            final_answer=parsed.final_answer,
            answer_parsed=parsed.answer_parsed,
            format_ok=parsed.format_ok and not resp.truncated,
            issues=issues,
            truncated=resp.truncated,
            raw_output=resp.text,
            ocr=ocr_info,
            timing=Timing(
                preprocess_ms=preprocess_ms,
                ocr_ms=ocr_info.latency_ms if ocr_info else 0.0,
                vlm_ms=round(resp.latency_ms, 1),
                total_ms=_ms(t_total),
            ),
            usage=Usage(prompt_tokens=resp.prompt_tokens, completion_tokens=resp.completion_tokens),
            model=ModelInfo(name=resp.model, adapter=self.settings.vlm.adapter, prompt_version=PROMPT_VERSION),
        )
