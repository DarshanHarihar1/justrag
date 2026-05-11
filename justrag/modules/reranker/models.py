from __future__ import annotations

from pydantic import BaseModel, Field


class RerankerKey(BaseModel):
    provider: str
    model: str | None = None

    @property
    def slug(self) -> str:
        return "baseline" if self.provider == "none" else f"{self.provider}/{self.model}"

    @property
    def is_local(self) -> bool:
        return self.provider in {"bge", "none"}


class RerankerMetrics(BaseModel):
    ndcg_at_5: float
    recall_at_10: float
    mrr: float


class RerankerRunResult(BaseModel):
    reranker: RerankerKey
    metrics: RerankerMetrics
    latency_avg_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
    cost_usd: float
    cost_per_1k_pairs: float
    n_pairs_scored: int


class RerankerArtefacts(BaseModel):
    baseline: RerankerRunResult
    candidates: list[RerankerRunResult] = Field(default_factory=list)
    deltas: dict[str, dict[str, float]] = Field(default_factory=dict)
    best_quality: RerankerRunResult
    best_value: RerankerRunResult
    sla_recommended: RerankerRunResult | None = None
    latency_budget_p95_ms_target: float | None = None
