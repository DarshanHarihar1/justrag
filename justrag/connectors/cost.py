from __future__ import annotations

from dataclasses import dataclass

from justrag.core.results import CostEvent


@dataclass(frozen=True)
class RateCard:
    input_per_1k: float
    output_per_1k: float = 0.0


DEFAULT_RATE_CARDS: dict[tuple[str, str], RateCard] = {
    ("openai", "text-embedding-3-small"): RateCard(input_per_1k=0.00002),
    ("openai", "text-embedding-3-large"): RateCard(input_per_1k=0.00013),
}


def estimate_usd(
    *,
    provider: str,
    model: str,
    input_tokens: int,
    output_tokens: int = 0,
) -> float:
    card = DEFAULT_RATE_CARDS.get((provider, model))
    if card is None:
        return 0.0
    return (input_tokens / 1000.0) * card.input_per_1k + (output_tokens / 1000.0) * card.output_per_1k


def build_cost_event(
    *,
    provider: str,
    model: str,
    operation: str,
    input_tokens: int,
    output_tokens: int = 0,
    n_items: int = 0,
    latency_ms: int = 0,
    cached: bool = False,
) -> CostEvent:
    usd = estimate_usd(provider=provider, model=model, input_tokens=input_tokens, output_tokens=output_tokens)
    return CostEvent(
        provider=provider,
        model=model,
        operation=operation,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        n_items=n_items,
        usd=usd,
        latency_ms=latency_ms,
        cached=cached,
    )
