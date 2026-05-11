from __future__ import annotations

from justrag.connectors.cost import build_cost_event, estimate_usd


def test_estimate_usd_known_rate_card() -> None:
    usd = estimate_usd(provider="openai", model="text-embedding-3-small", input_tokens=1000)
    assert usd > 0.0


def test_build_cost_event_fields() -> None:
    event = build_cost_event(
        provider="openai",
        model="text-embedding-3-small",
        operation="embed",
        input_tokens=123,
        n_items=3,
        latency_ms=42,
    )
    assert event.provider == "openai"
    assert event.operation == "embed"
    assert event.input_tokens == 123
    assert event.n_items == 3
