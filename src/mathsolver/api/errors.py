"""Uniform error responses: {"error": {"code": ..., "message": ...}, "request_id": ...}.

| status | code               | meaning for the client                          |
|--------|--------------------|-------------------------------------------------|
| 400    | invalid_image      | not a decodable image -> retake / pick another  |
| 413    | file_too_large     | over api.max_upload_mb -> compress / crop       |
| 415    | unsupported_type   | not PNG/JPEG/WebP/BMP                           |
| 422    | validation_error   | malformed request (missing field, bad form)     |
| 502    | vlm_error          | model server rejected the request               |
| 503    | vlm_unavailable    | model server down or busy -> retry later        |
| 503    | server_busy        | concurrency limit reached, queue wait timed out |
"""
from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from mathsolver.api.observability import request_id_var
from mathsolver.preprocess import ImageDecodeError
from mathsolver.vlm.client import VLMError, VLMUnavailable


class APIError(Exception):
    def __init__(self, status: int, code: str, message: str, headers: dict[str, str] | None = None):
        super().__init__(message)
        self.status, self.code, self.message, self.headers = status, code, message, headers


def error_response(status: int, code: str, message: str, headers: dict[str, str] | None = None) -> JSONResponse:
    body = {"error": {"code": code, "message": message}, "request_id": request_id_var.get()}
    return JSONResponse(body, status_code=status, headers=headers)


def register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(APIError)
    async def _api_error(_: Request, e: APIError) -> JSONResponse:
        return error_response(e.status, e.code, e.message, e.headers)

    @app.exception_handler(ImageDecodeError)
    async def _bad_image(_: Request, e: ImageDecodeError) -> JSONResponse:
        return error_response(400, "invalid_image", str(e))

    @app.exception_handler(VLMUnavailable)
    async def _vlm_down(_: Request, e: VLMUnavailable) -> JSONResponse:
        return error_response(503, "vlm_unavailable", "Model server is unavailable, try again later.",
                              headers={"Retry-After": "10"})

    @app.exception_handler(VLMError)
    async def _vlm_error(_: Request, e: VLMError) -> JSONResponse:
        return error_response(502, "vlm_error", str(e))

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, e: RequestValidationError) -> JSONResponse:
        msg = "; ".join(f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors())
        return error_response(422, "validation_error", msg)
