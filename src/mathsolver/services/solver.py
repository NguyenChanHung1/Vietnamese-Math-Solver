"""Task 1.7 / 2.4: image bytes -> SolveResult (preprocess -> optional OCR -> VLM -> parse).

Two stages so the streaming endpoint can reject a bad upload with a normal HTTP error
before any bytes of the event stream are sent:
  prepare()  - CPU work, raises ImageDecodeError
  solve() / stream()  - talk to the VLM, raise VLMError / VLMUnavailable
"""
from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Protocol

from PIL import Image

from mathsolver.core.config import Settings
from mathsolver.services.parser import parse_solution
from mathsolver.services.preprocess import prepare_image
from mathsolver.services.prompts import PROMPT_VERSION, build_messages
from mathsolver.models.solve import ModelInfo, OCRInfo, SolveResult, Timing, Usage
from mathsolver.services.streaming import SectionSplitter
from mathsolver.services.vlm_client import VLMClient, VLMResponse


class OCREngine(Protocol):
    """Implemented by the OCR backends of task 1.3. Must be safe to call from a worker thread."""

    name: str

    def extract(self, image: Image.Image) -> list[str]:
        """Return LaTeX blocks found in the image."""
        ...


@dataclass
class PreparedRequest:
    request_id: str
    messages: list[dict[str, Any]]
    ocr: OCRInfo | None
    preprocess_ms: float
    t_start: float


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 1)


class SolverPipeline:
    def __init__(self, settings: Settings, client: VLMClient, ocr: OCREngine | None = None):
        self.settings = settings
        self.client = client
        self.ocr = ocr

    async def prepare(self, image_bytes: bytes, use_ocr: bool = True, request_id: str | None = None) -> PreparedRequest:
        t_start = time.perf_counter()
        pp = self.settings.preprocess
        # PIL decode/resize/PNG encode are CPU-bound: keep them off the event loop.
        image = await asyncio.to_thread(prepare_image, image_bytes, pp.max_side, pp.min_side)
        preprocess_ms = _ms(t_start)

        ocr_info = None
        if use_ocr and self.ocr is not None:
            t0 = time.perf_counter()
            blocks = await asyncio.to_thread(self.ocr.extract, image.image)
            ocr_info = OCRInfo(engine=self.ocr.name, latex_blocks=blocks, latency_ms=_ms(t0))

        return PreparedRequest(
            request_id=request_id or uuid.uuid4().hex[:12],
            messages=build_messages(image.data_url, ocr_latex=ocr_info.latex_blocks if ocr_info else None),
            ocr=ocr_info,
            preprocess_ms=preprocess_ms,
            t_start=t_start,
        )

    def _result(self, req: PreparedRequest, resp: VLMResponse) -> SolveResult:
        parsed = parse_solution(resp.text)
        issues = list(parsed.issues)
        if resp.truncated:
            issues.append("generation hit max_tokens")
        return SolveResult(
            request_id=req.request_id,
            problem=parsed.problem,
            think=parsed.think,
            steps=parsed.steps,
            final_answer=parsed.final_answer,
            answer_parsed=parsed.answer_parsed,
            format_ok=parsed.format_ok and not resp.truncated,
            issues=issues,
            truncated=resp.truncated,
            raw_output=resp.text,
            ocr=req.ocr,
            timing=Timing(
                preprocess_ms=req.preprocess_ms,
                ocr_ms=req.ocr.latency_ms if req.ocr else 0.0,
                vlm_ms=round(resp.latency_ms, 1),
                total_ms=_ms(req.t_start),
            ),
            usage=Usage(prompt_tokens=resp.prompt_tokens, completion_tokens=resp.completion_tokens),
            model=ModelInfo(name=resp.model, adapter=self.settings.vlm.adapter, prompt_version=PROMPT_VERSION),
        )

    async def solve(self, image_bytes: bytes, use_ocr: bool = True, request_id: str | None = None) -> SolveResult:
        """Raises ImageDecodeError (bad upload) or VLMError/VLMUnavailable (server side)."""
        req = await self.prepare(image_bytes, use_ocr, request_id)
        return await self.generate(req)

    async def generate(self, req: PreparedRequest) -> SolveResult:
        return self._result(req, await self.client.generate(req.messages))

    async def stream(self, req: PreparedRequest) -> AsyncIterator[tuple[str, Any]]:
        """Yield ("delta", {"section", "text"}) events, then ("done", SolveResult)."""
        splitter = SectionSplitter()
        async for item in self.client.stream(req.messages):
            if isinstance(item, VLMResponse):
                for section, text in splitter.flush():
                    yield "delta", {"section": section, "text": text}
                yield "done", self._result(req, item)
                return
            for section, text in splitter.feed(item):
                yield "delta", {"section": section, "text": text}
