"""Task 1.5: async client for the vLLM OpenAI-compatible server.

The client knows nothing about prompts or parsing; it sends chat messages and returns text
plus token usage and latency. Swapping the base model for an SFT checkpoint/LoRA is a
config change (VLMConfig.model / adapter), not a code change.
"""
from __future__ import annotations

import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import httpx
import openai
from openai import AsyncOpenAI

from mathsolver.core.config import VLMConfig


class VLMError(RuntimeError):
    """The VLM server returned an error for this request."""


class VLMUnavailable(VLMError):
    """The VLM server cannot be reached or timed out (maps to HTTP 503)."""


@dataclass(frozen=True)
class VLMResponse:
    text: str
    model: str
    finish_reason: str | None
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float

    @property
    def truncated(self) -> bool:
        return self.finish_reason == "length"


class VLMClient:
    def __init__(self, cfg: VLMConfig, http_client: httpx.AsyncClient | None = None):
        self.cfg = cfg
        self._client = AsyncOpenAI(
            base_url=cfg.base_url,
            api_key=cfg.api_key,
            timeout=cfg.timeout_s,
            max_retries=cfg.max_retries,  # SDK retries connection errors, 408/409/429/5xx with backoff
            http_client=http_client,
        )

    @property
    def model(self) -> str:
        return self.cfg.request_model

    def _sampling(self, overrides: dict[str, Any]) -> dict[str, Any]:
        params = self.cfg.sampling.model_dump()
        params.update({k: v for k, v in overrides.items() if v is not None})
        return params

    async def generate(self, messages: list[dict[str, Any]], **overrides: Any) -> VLMResponse:
        t0 = time.perf_counter()
        try:
            r = await self._client.chat.completions.create(
                model=self.model, messages=messages, **self._sampling(overrides)
            )
        except (openai.APIConnectionError, openai.APITimeoutError) as e:
            raise VLMUnavailable(f"VLM server unreachable at {self.cfg.base_url}: {e}") from e
        except openai.APIStatusError as e:
            if e.status_code >= 500:
                raise VLMUnavailable(f"VLM server error {e.status_code}: {e.message}") from e
            raise VLMError(f"VLM rejected request ({e.status_code}): {e.message}") from e

        choice = r.choices[0]
        usage = r.usage
        return VLMResponse(
            text=choice.message.content or "",
            model=r.model,
            finish_reason=choice.finish_reason,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            latency_ms=(time.perf_counter() - t0) * 1000,
        )

    async def stream(self, messages: list[dict[str, Any]], **overrides: Any) -> AsyncIterator[str | VLMResponse]:
        """Yield text deltas (str), then exactly one final VLMResponse with the full text and usage."""
        t0 = time.perf_counter()
        parts: list[str] = []
        model, finish, usage = self.model, None, None
        try:
            s = await self._client.chat.completions.create(
                model=self.model, messages=messages, stream=True,
                stream_options={"include_usage": True}, **self._sampling(overrides),
            )
            async for chunk in s:
                model = chunk.model or model
                if chunk.usage:
                    usage = chunk.usage
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                if choice.finish_reason:
                    finish = choice.finish_reason
                if choice.delta and choice.delta.content:
                    parts.append(choice.delta.content)
                    yield choice.delta.content
        except (openai.APIConnectionError, openai.APITimeoutError) as e:
            raise VLMUnavailable(f"VLM server unreachable at {self.cfg.base_url}: {e}") from e
        except openai.APIStatusError as e:
            if e.status_code >= 500:
                raise VLMUnavailable(f"VLM server error {e.status_code}: {e.message}") from e
            raise VLMError(f"VLM rejected request ({e.status_code}): {e.message}") from e
        yield VLMResponse(
            text="".join(parts),
            model=model,
            finish_reason=finish,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            latency_ms=(time.perf_counter() - t0) * 1000,
        )

    async def health(self) -> bool:
        """True if the server is up and serves the configured model id."""
        try:
            models = await self._client.with_options(timeout=5, max_retries=0).models.list()
        except openai.OpenAIError:
            return False
        return any(m.id == self.model for m in models.data)

    async def aclose(self) -> None:
        await self._client.close()
