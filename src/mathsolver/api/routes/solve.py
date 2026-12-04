"""Solve endpoints: one-shot JSON (/v1/solve) and Server-Sent Events (/v1/solve/stream)."""
from __future__ import annotations

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from fastapi.responses import StreamingResponse
from starlette.background import BackgroundTask

from mathsolver.core import messages as m
from mathsolver.core.concurrency import acquire_releasable, solve_slot
from mathsolver.core.errors import APIError, error_body
from mathsolver.core.observability import log_event
from mathsolver.models.solve import SolveResult
from mathsolver.services.prompts import PROMPT_VERSION
from mathsolver.services.vlm_client import VLMError, VLMUnavailable

router = APIRouter(prefix="/v1", tags=["solve"])

# Declared types we accept. octet-stream is allowed because some mobile uploaders send it;
# the bytes are then validated by actually decoding them (400 invalid_image if they are not an image).
ALLOWED_TYPES = {"image/png", "image/jpeg", "image/jpg", "image/webp", "image/bmp", "application/octet-stream"}

STREAM_DOC = (
    "text/event-stream. Events: `meta` {request_id, model, prompt_version}; "
    "`delta` {section: problem|think|solution|preamble|between, text}; "
    "`done` SolveResult; `error` {error: {code, message}, request_id}. "
    "Upload/image errors are normal JSON errors sent before the stream starts."
)


# ---------- request: validated upload, shared by both endpoints ----------

@dataclass(frozen=True)
class SolveRequest:
    image_bytes: bytes
    use_ocr: bool
    request_id: str


async def read_upload(image: UploadFile, max_bytes: int) -> bytes:
    content_type = (image.content_type or "application/octet-stream").split(";")[0].strip().lower()
    if content_type not in ALLOWED_TYPES:
        raise APIError(415, m.UNSUPPORTED_TYPE, m.UNSUPPORTED_TYPE_MSG.format(ctype=content_type))
    data = await image.read(max_bytes + 1)  # never hold more than the limit + 1 byte
    if len(data) > max_bytes:
        raise APIError(413, m.FILE_TOO_LARGE, m.FILE_TOO_LARGE_MSG.format(mb=max_bytes // (1024 * 1024)))
    if not data:
        raise APIError(400, m.INVALID_IMAGE, m.EMPTY_FILE_MSG)
    return data


async def solve_request(
    request: Request,
    image: Annotated[UploadFile, File(description="Photo or scan of the problem (PNG/JPEG/WebP)")],
    use_ocr: Annotated[bool, Form(description="Add OCR hints if an OCR engine is configured")] = True,
) -> SolveRequest:
    """FastAPI dependency: rejects bad uploads (413/415/400) before any work is done."""
    max_bytes = request.app.state.settings.api.max_upload_mb * 1024 * 1024
    return SolveRequest(
        image_bytes=await read_upload(image, max_bytes),
        use_ocr=use_ocr,
        request_id=request.state.request_id,
    )


# ---------- endpoints ----------

def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _log_solve(result: SolveResult, streamed: bool = False) -> None:
    log_event("solve", streamed=streamed, format_ok=result.format_ok, answer_parsed=result.answer_parsed,
              truncated=result.truncated, issues=result.issues, **result.timing.model_dump(),
              **result.usage.model_dump())


@router.post("/solve", response_model=SolveResult, responses=m.SOLVE_ERROR_RESPONSES)
async def solve(request: Request, req: Annotated[SolveRequest, Depends(solve_request)]) -> SolveResult:
    st = request.app.state
    async with solve_slot(st.slots, st.settings.api.queue_timeout_s):
        result = await st.pipeline.solve(req.image_bytes, use_ocr=req.use_ocr, request_id=req.request_id)
    _log_solve(result)
    return result


@router.post(
    "/solve/stream",
    responses={**m.SOLVE_ERROR_RESPONSES,
               200: {"description": STREAM_DOC, "content": {"text/event-stream": {}}}},
)
async def solve_stream(request: Request, req: Annotated[SolveRequest, Depends(solve_request)]) -> StreamingResponse:
    st = request.app.state
    rid = req.request_id
    release = await acquire_releasable(st.slots, st.settings.api.queue_timeout_s)
    try:
        prepared = await st.pipeline.prepare(req.image_bytes, use_ocr=req.use_ocr, request_id=rid)
    except BaseException:
        release()
        raise

    async def events() -> AsyncIterator[str]:
        try:
            yield _sse("meta", {"request_id": rid, "model": st.settings.vlm.request_model,
                                "prompt_version": PROMPT_VERSION})
            async for kind, data in st.pipeline.stream(prepared):
                if kind == "done":
                    _log_solve(data, streamed=True)
                    yield _sse("done", data.model_dump(mode="json"))
                else:
                    yield _sse(kind, data)
        except VLMUnavailable:
            yield _sse("error", error_body(m.VLM_UNAVAILABLE, m.VLM_UNAVAILABLE_MSG))
        except VLMError as e:
            yield _sse("error", error_body(m.VLM_ERROR, str(e)))
        finally:
            release()

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},  # no proxy buffering
        background=BackgroundTask(release),  # also runs if the client disconnects before streaming
    )
