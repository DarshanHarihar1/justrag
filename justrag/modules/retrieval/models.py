from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class RetrievalMode(str, Enum):
    DENSE = "dense"
    SPARSE = "sparse"
    HYBRID = "hybrid"


class RetrievedChunk(BaseModel):
    chunk_id: str
    score: float
    rank: int
    text: str
    source: str
    page: int | None = None


class QueryTrace(BaseModel):
    query_id: str
    query_text: str
    mode: RetrievalMode
    retrieved: list[RetrievedChunk]
    relevant_chunk_ids: list[str]
    relevant_chunk_text: dict[str, str] = Field(default_factory=dict)
    metrics: dict[str, float]
    latency: dict[str, float]
    diagnosis: str | None = None


class FailureCluster(BaseModel):
    pattern: str
    n_queries: int
    sample_query_ids: list[str]
    suggested_action: str


class LatencyStep(BaseModel):
    name: str
    avg_ms: float
    p95_ms: float
    step_share: float


class LatencyBreakdown(BaseModel):
    total_avg_ms: float
    steps: list[LatencyStep] = Field(default_factory=list)


class ModeMetrics(BaseModel):
    ndcg_at_5: float
    recall_at_10: float
    rr: float


class RetrievalArtefacts(BaseModel):
    primary_mode: RetrievalMode
    per_mode_metrics: dict[RetrievalMode, ModeMetrics]
    latency_breakdown: LatencyBreakdown
    n_zero_recall: int
    failure_clusters: list[FailureCluster] = Field(default_factory=list)
    traces: list[QueryTrace] = Field(default_factory=list)
    best_mode: RetrievalMode
