from __future__ import annotations

import asyncio

import respx
from httpx import Response

from justrag.connectors.embeddings.openai import OpenAIEmbedder
from justrag.core.config import EmbeddingConfig


@respx.mock
def test_openai_embedder_with_mock(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    route = respx.post("https://api.openai.com/v1/embeddings").mock(
        return_value=Response(
            200,
            json={
                "data": [{"embedding": [0.1, 0.2, 0.3]}],
                "usage": {"prompt_tokens": 42},
            },
        )
    )
    connector = OpenAIEmbedder(EmbeddingConfig(provider="openai", model="text-embedding-3-small"))
    vectors = asyncio.run(connector.embed_passages(["hello"]))
    assert route.called
    assert vectors == [[0.1, 0.2, 0.3]]
    assert connector.last_cost_event is not None
    assert connector.last_cost_event.operation == "embed"
