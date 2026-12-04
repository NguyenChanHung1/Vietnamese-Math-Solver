"""Bounded number of solves in flight (api.max_concurrency); waiting too long -> 503 server_busy."""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from mathsolver.core import messages as m
from mathsolver.core.errors import APIError


async def _acquire(slots: asyncio.Semaphore, timeout_s: float) -> None:
    try:
        await asyncio.wait_for(slots.acquire(), timeout=timeout_s)
    except TimeoutError:
        raise APIError(503, m.SERVER_BUSY, m.SERVER_BUSY_MSG,
                       headers={"Retry-After": str(m.SERVER_BUSY_RETRY_AFTER_S)}) from None


@asynccontextmanager
async def solve_slot(slots: asyncio.Semaphore, timeout_s: float) -> AsyncIterator[None]:
    """Hold a slot for the duration of a request/response solve."""
    await _acquire(slots, timeout_s)
    try:
        yield
    finally:
        slots.release()


async def acquire_releasable(slots: asyncio.Semaphore, timeout_s: float) -> Callable[[], None]:
    """Acquire a slot for a streaming response; returns an idempotent release function, so it can
    be called both when the stream ends and as a background task (client disconnected early)."""
    await _acquire(slots, timeout_s)
    released = False

    def release() -> None:
        nonlocal released
        if not released:
            released = True
            slots.release()

    return release
