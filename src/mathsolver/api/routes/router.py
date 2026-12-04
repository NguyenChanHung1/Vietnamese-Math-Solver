"""Aggregates all route modules into one router mounted by main.create_app."""
from fastapi import APIRouter

from mathsolver.api.routes import health, solve

api_router = APIRouter()
api_router.include_router(health.router)
api_router.include_router(solve.router)
