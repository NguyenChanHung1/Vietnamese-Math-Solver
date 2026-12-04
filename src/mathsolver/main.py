"""FastAPI application factory and entry point.

Run:  uv run python -m mathsolver.main [--reload]      (host/port from configs/inference.yaml)
  or: uv run uvicorn mathsolver.main:create_app --factory --port 8080

Layout (services/ and models/ never import FastAPI, api/ or core/ except core.config;
enforced by tests/test_architecture.py):
  api/routes/   health (/health, /v1/info), solve (/v1/solve, /v1/solve/stream + upload checks), router
  core/         app foundation: config, event_handlers (lifespan), errors, messages, concurrency,
                observability
  models/       pure data schemas: solve (SolveResult), health
  services/     the math solver, no HTTP: solver (SolverPipeline), preprocess, prompts, vlm_client,
                parser, streaming (labels streamed text as problem/think/solution)
"""
from __future__ import annotations

import argparse

import uvicorn
from fastapi import FastAPI

from mathsolver import __version__
from mathsolver.api.routes.router import api_router
from mathsolver.core.config import Settings, get_settings
from mathsolver.core.errors import register_error_handlers
from mathsolver.core.event_handlers import build_lifespan
from mathsolver.core.observability import RequestContextMiddleware, setup_logging
from mathsolver.services.solver import OCREngine
from mathsolver.services.vlm_client import VLMClient


def create_app(
    settings: Settings | None = None,
    client: VLMClient | None = None,
    ocr: OCREngine | None = None,
) -> FastAPI:
    """App factory. Tests inject a client backed by a fake server; production builds its own."""
    settings = settings or get_settings()
    setup_logging(settings.api.log_level)

    app = FastAPI(
        title="Multimodal Math Solver",
        version=__version__,
        description="Photo of a math problem -> step-by-step solution with a \\boxed{} answer.",
        lifespan=build_lifespan(settings, client, ocr),
    )
    register_error_handlers(app)
    app.add_middleware(RequestContextMiddleware)
    app.include_router(api_router)
    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reload", action="store_true", help="auto-reload on code changes (development)")
    args = ap.parse_args()
    api = get_settings().api
    uvicorn.run("mathsolver.main:create_app", factory=True, host=api.host, port=api.port,
                reload=args.reload, log_level="warning")  # requests are logged as JSON by the app


if __name__ == "__main__":
    main()
