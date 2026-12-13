"""Thin async client to llama-server's OpenAI-compatible API."""
from __future__ import annotations

from typing import Any, AsyncIterator

import httpx

from config import SETTINGS


class EngineClient:
    def __init__(self, base_url: str | None = None, api_key: str | None = None) -> None:
        self.base = base_url or SETTINGS.engine_base_url
        self.key = api_key or SETTINGS.api_key
        self._client = httpx.AsyncClient(
            base_url=self.base,
            timeout=httpx.Timeout(1800.0, connect=10.0),
            headers={"Authorization": f"Bearer {self.key}"},
            limits=httpx.Limits(max_connections=8, max_keepalive_connections=4),
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        r = await self._client.post("/v1/chat/completions", json=payload)
        r.raise_for_status()
        return r.json()

    async def stream_chat(self, payload: dict[str, Any]) -> AsyncIterator[str]:
        """Yield raw SSE lines (including the final [DONE]) from llama-server."""
        async with self._client.stream("POST", "/v1/chat/completions", json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                yield line

    async def health(self) -> bool:
        try:
            r = await self._client.get("/health", timeout=5.0)
            return r.status_code == 200
        except httpx.HTTPError:
            return False
