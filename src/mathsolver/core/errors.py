"""Uniform error responses: {"error": {"code": ..., "message": ...}, "request_id": ...}.

Codes and messages live in core/messages.py.
"""
from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from mathsolver.core import messages as m
from mathsolver.core.observability import request_id_var
from mathsolver.services.preprocess import ImageDecodeError
from mathsolver.services.vlm_client import VLMError, VLMUnavailable


class APIError(Exception):
    def __init__(self, status: int, code: str, message: str, headers: dict[str, str] | None = None):
        super().__init__(message)
        self.status, self.code, self.message, self.headers = status, code, message, headers


def error_body(code: str, message: str) -> dict:
    return {"error": {"code": code, "message": message}, "request_id": request_id_var.get()}


def error_response(status: int, code: str, message: str, headers: dict[str, str] | None = None) -> JSONResponse:
    return JSONResponse(error_body(code, message), status_code=status, headers=headers)


def register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(APIError)
    async def _api_error(_: Request, e: APIError) -> JSONResponse:
        return error_response(e.status, e.code, e.message, e.headers)

    @app.exception_handler(ImageDecodeError)
    async def _bad_image(_: Request, e: ImageDecodeError) -> JSONResponse:
        return error_response(400, m.INVALID_IMAGE, str(e))

    @app.exception_handler(VLMUnavailable)
    async def _vlm_down(_: Request, e: VLMUnavailable) -> JSONResponse:
        return error_response(503, m.VLM_UNAVAILABLE, m.VLM_UNAVAILABLE_MSG,
                              headers={"Retry-After": str(m.VLM_UNAVAILABLE_RETRY_AFTER_S)})

    @app.exception_handler(VLMError)
    async def _vlm_error(_: Request, e: VLMError) -> JSONResponse:
        return error_response(502, m.VLM_ERROR, str(e))

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, e: RequestValidationError) -> JSONResponse:
        msg = "; ".join(f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors())
        return error_response(422, m.VALIDATION_ERROR, msg)
