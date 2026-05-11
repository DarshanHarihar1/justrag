from __future__ import annotations

from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field

from justrag.core.config import JustragConfig


class VerdictLevel(str, Enum):
    GOOD = "good"
    WARNING = "warning"
    CRITICAL = "critical"
    SKIPPED = "skipped"


class Verdict(BaseModel):
    level: VerdictLevel
    headline: str
    detail: str | None = None
    metric: str | None = None
    value: float | None = None
    threshold: float | None = None
    model_config = ConfigDict(frozen=True)


class WarningLevel(str, Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class Warning(BaseModel):
    level: WarningLevel
    source: str
    message: str
    remediation: str | None = None
    model_config = ConfigDict(frozen=True)


class Recommendation(BaseModel):
    module: str
    summary: str
    rationale: str
    config_patch: dict[str, Any]
    expected_delta: dict[str, float] = Field(default_factory=dict)
    confidence: float
    requires_full_rerun: bool = False
    model_config = ConfigDict(frozen=True)


class FailedThreshold(BaseModel):
    module: str
    metric: str
    value: float | None = None
    threshold: float | None = None
    model_config = ConfigDict(frozen=True)


TArtefact = TypeVar("TArtefact", bound=BaseModel)


class ModuleResult(BaseModel, Generic[TArtefact]):
    module: str
    started_at: datetime
    duration_ms: int
    verdict: Verdict
    metrics: dict[str, float]
    artefacts: TArtefact
    warnings: list[Warning] = Field(default_factory=list)
    recommendations: list[Recommendation] = Field(default_factory=list)
    cost_usd: float = 0.0
    cache_hit_ratio: float | None = None
    model_config = ConfigDict(frozen=True)


class ScanContext(BaseModel):
    config: JustragConfig
    config_path: Path | None = None
    corpus: Any | None = None
    queries: list[Any] = Field(default_factory=list)
    ground_truth: Any | None = None
    detected_language: str = "unknown"
    cache_dir: Path
    run_id: str
    started_at: datetime
    chunk_store: dict[str, Any] = Field(default_factory=dict)
    chunking_best: Any | None = None
    scratch: dict[str, Any] = Field(default_factory=dict)
    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)


class ScanResult(BaseModel):
    run_id: str
    started_at: datetime | None = None
    config_path: Path | None = None
    config_snapshot: JustragConfig
    context_summary: dict[str, Any] = Field(default_factory=dict)
    module_results: dict[str, ModuleResult[Any]] = Field(default_factory=dict)
    overall_warnings: list[Warning] = Field(default_factory=list)
    total_cost_usd: float = 0.0
    total_duration_ms: int = 0
    ci_status: Literal["pass", "fail"] | None = None
    failed_thresholds: list[FailedThreshold] = Field(default_factory=list)
    model_config = ConfigDict(frozen=True)


class CostEvent(BaseModel):
    provider: str
    model: str
    operation: Literal["embed", "rerank", "judge", "generate"]
    input_tokens: int = 0
    output_tokens: int = 0
    n_items: int = 0
    usd: float
    latency_ms: int
    cached: bool = False
    model_config = ConfigDict(frozen=True)
