from __future__ import annotations

from .models import ModeMetrics, RetrievalMode


def best_mode(per_mode_metrics: dict[RetrievalMode, ModeMetrics]) -> RetrievalMode:
    return sorted(per_mode_metrics.items(), key=lambda item: item[1].ndcg_at_5, reverse=True)[0][0]
