from __future__ import annotations

import time

import httpx

from justrag.core.config import EmbeddingConfig
from justrag.core.errors import ConnectorError

from ..auth import ensure_auth_available, resolve_api_key
from ..cost import build_cost_event
from ..ratelimit import FixedWindowRateLimiter
from ..retry import with_retry


class OpenAIEmbedder:
    provider = "openai"
    is_local = False

    def __init__(self, cfg: EmbeddingConfig) -> None:
        self.model = cfg.model
        self.api_key = resolve_api_key(cfg.api_key, env_var="OPENAI_API_KEY", required=True)
        ensure_auth_available(self.api_key, provider=self.provider)
        self._client = httpx.AsyncClient(
            base_url="https://api.openai.com/v1",
            timeout=30.0,
            headers={"Authorization": f"Bearer {self.api_key}"},
        )
        self._limiter = FixedWindowRateLimiter(max_calls=60, per_seconds=60.0)
        self.last_cost_event = None

    async def embed_passages(self, texts: list[str]) -> list[list[float]]:
        async def request_once() -> list[list[float]]:
            started = time.perf_counter()
            response = await self._client.post(
                "/embeddings",
                json={"model": self.model, "input": texts},
            )
            if response.status_code >= 400:
                raise ConnectorError(
                    f"OpenAI embedding request failed: {response.status_code}",
                    code="connector.openai.embed_failed",
                    remediation=response.text,
                )
            payload = response.json()
            vectors = [item["embedding"] for item in payload["data"]]
            usage = payload.get("usage", {})
            self.last_cost_event = build_cost_event(
                provider=self.provider,
                model=self.model,
                operation="embed",
                input_tokens=int(usage.get("prompt_tokens", 0)),
                output_tokens=0,
                n_items=len(texts),
                latency_ms=int((time.perf_counter() - started) * 1000),
            )
            return vectors

        return await self._limiter.run(lambda: with_retry(request_once))

    async def embed_query(self, text: str) -> list[float]:
        vectors = await self.embed_passages([text])
        return vectors[0] if vectors else []
