from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class LatencyMeasurement(BaseModel):
    p50_ms: float
    p95_ms: float
    p99_ms: float
    mean_ms: float
    n_queries: int


class WarmColdProfile(BaseModel):
    warm: LatencyMeasurement
    cold: LatencyMeasurement | None = None
    cold_unavailable_reason: str | None = "v1_no_os_cache_probe"


class AnnAccuracy(BaseModel):
    n_queries: int
    top_k: int
    ann_recall: float
    per_query_recall: list[float] = Field(default_factory=list)
    exact_top_k_source: Literal["brute_force_faiss"] = "brute_force_faiss"


class EfSweepRow(BaseModel):
    ef_search: int
    ann_recall: float
    p95_ms: float
    p50_ms: float


class VectorDBArtefacts(BaseModel):
    profile: WarmColdProfile
    ann: AnnAccuracy
    ef_sweep: list[EfSweepRow] = Field(default_factory=list)
    recommended_ef: int | None = None
    db_provider: str
    collection_name: str
    is_self_hosted: bool
