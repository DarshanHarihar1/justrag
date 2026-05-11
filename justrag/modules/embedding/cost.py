from __future__ import annotations

from justrag.connectors.cost import estimate_usd
from justrag.core.config import JustragConfig

from .models import ModelKey


def estimate_preflight_cost_usd(cfg: JustragConfig, candidates: list[ModelKey], n_texts: int) -> float:
    # Approximation: 200 tokens per text.
    est_tokens = n_texts * 200
    return sum(
        estimate_usd(provider=model.provider, model=model.model, input_tokens=est_tokens)
        for model in candidates
    )


def budget_exceeded(cfg: JustragConfig, estimated_cost: float) -> bool:
    budget = cfg.runtime.cost_budget_usd
    return budget is not None and estimated_cost > budget
