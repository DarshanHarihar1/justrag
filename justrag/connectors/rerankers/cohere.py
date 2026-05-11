from __future__ import annotations

import httpx

from justrag.core.config import RerankerConfig
from justrag.core.errors import ConnectorError

from ..auth import ensure_auth_available, resolve_api_key
from ..retry import with_retry


class CohereReranker:
    provider = "cohere"
    is_local = False

    def __init__(self, cfg: RerankerConfig) -> None:
        self.model = cfg.model or "rerank-english-v3.0"
        self._api_key = resolve_api_key(cfg.api_key, env_var="COHERE_API_KEY", required=False)
        self._client = httpx.AsyncClient(base_url="https://api.cohere.com", timeout=20.0)

    async def rerank(self, query: str, passages: list[str]) -> list[float]:
        ensure_auth_available(self._api_key, provider=self.provider)

        async def request_once() -> list[float]:
            response = await self._client.post(
                "/v1/rerank",
                headers={"Authorization": f"Bearer {self._api_key}"},
                json={
                    "model": self.model,
                    "query": query,
                    "documents": passages,
                    "top_n": len(passages),
                },
            )
            if response.status_code >= 400:
                raise ConnectorError(
                    f"Cohere rerank failed: {response.status_code}",
                    code="connector.cohere.rerank_failed",
                    remediation=response.text,
                )
            result = response.json().get("results", [])
            scores = [0.0] * len(passages)
            for row in result:
                index = int(row.get("index", -1))
                if 0 <= index < len(scores):
                    scores[index] = float(row.get("relevance_score", 0.0))
            return scores

        return await with_retry(request_once)

    def estimate_cost_usd(self, *, n_pairs: int, avg_passage_tokens: int) -> float:
        _ = avg_passage_tokens
        # rough placeholder cost for cohere rerank v3 pairs
        return (n_pairs / 1000.0) * 2.0
