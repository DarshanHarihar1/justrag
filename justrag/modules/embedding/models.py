from __future__ import annotations

from pydantic import BaseModel, Field


class ModelKey(BaseModel):
    provider: str
    model: str


class EmbeddingHealth(BaseModel):
    intra_cosine_mean: float
    intra_cosine_std: float
    outlier_count: int
    outlier_chunk_ids: list[str] = Field(default_factory=list)
    query_doc_alignment_mean: float
    n_chunks_evaluated: int


class EmbeddingRunResult(BaseModel):
    model: ModelKey
    ndcg_at_5: float
    recall_at_10: float
    mrr: float
    avg_latency_ms: float
    cost_usd: float
    is_local: bool
    prompt_template_used: bool
    health: EmbeddingHealth
    raw_ndcg_at_5: float | None = None
    template_gap_ndcg_at_5: float | None = None


class EmbeddingArtefacts(BaseModel):
    runs: list[EmbeddingRunResult]
    best: EmbeddingRunResult
    best_value: EmbeddingRunResult
    sample_chunk_ids: list[str]
    template_gaps: dict[str, float] = Field(default_factory=dict)
