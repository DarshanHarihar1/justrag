from __future__ import annotations

from datetime import datetime, timezone
import asyncio
from typing import Any

from pydantic import BaseModel, Field

from justrag.connectors import registry
from justrag.core.config import (
    ChunkingConfig,
    EmbeddingConfig,
    JustragConfig,
    RerankerConfig,
    RetrievalConfig,
)
from justrag.core.results import ModuleResult, Recommendation, ScanContext, ScanResult, Verdict, VerdictLevel
from justrag.modules.chunking import ChunkingAnalyzer
from justrag.modules.embedding import EmbeddingBenchmarker
from justrag.modules.reranker import RerankerImpactAnalyzer
from justrag.modules.retrieval import RetrievalScorer
from justrag.modules.vectordb import VectorDBProfiler
from justrag.modules.judge import JudgeEvaluator


DEFAULT_MODULE_ORDER = ["chunking", "embedding", "vectordb", "retrieval", "reranker"]


class EffectiveConfig(BaseModel):
    chunking: ChunkingConfig
    embedding: EmbeddingConfig
    retrieval: RetrievalConfig
    reranker: RerankerConfig


class RunState(BaseModel):
    effective_config: EffectiveConfig
    best_by_module: dict[str, Recommendation] = Field(default_factory=dict)
    shared: dict[str, Any] = Field(default_factory=dict)


class StubArtefact(BaseModel):
    mode: str = "dry-run"
    notes: str = "stub module output"


class ConnectorBundle(BaseModel):
    embedder_provider: str
    vectordb_provider: str


def build_run_state(config: JustragConfig) -> RunState:
    return RunState(
        effective_config=EffectiveConfig(
            chunking=config.chunking,
            embedding=config.embedding,
            retrieval=config.retrieval,
            reranker=config.reranker,
        )
    )


def build_connectors(config: JustragConfig) -> ConnectorBundle:
    # Build once here so future module integration can use registry wiring.
    embedder = registry.make_embedder(config.embedding)
    vectordb = registry.make_vectordb(config.vectordb)
    return ConnectorBundle(embedder_provider=embedder.provider, vectordb_provider=vectordb.provider)


def _apply_config_patch(run_state: RunState, config_patch: dict[str, Any]) -> None:
    data = run_state.effective_config.model_dump(mode="python")
    for pointer, value in config_patch.items():
        if not pointer.startswith("/"):
            continue
        keys = [segment for segment in pointer.split("/") if segment]
        if not keys:
            continue
        cursor: Any = data
        for key in keys[:-1]:
            if not isinstance(cursor, dict) or key not in cursor:
                cursor = None
                break
            cursor = cursor[key]
        if isinstance(cursor, dict):
            last = keys[-1]
            if last in cursor:
                cursor[last] = value
    run_state.effective_config = EffectiveConfig.model_validate(data)


def apply_recommendations(run_state: RunState, recommendations: list[Recommendation]) -> None:
    for recommendation in recommendations:
        run_state.best_by_module[recommendation.module] = recommendation
        if recommendation.requires_full_rerun:
            continue
        _apply_config_patch(run_state, recommendation.config_patch)


def _stub_module_result(module_name: str, started_at: datetime) -> ModuleResult[StubArtefact]:
    return ModuleResult(
        module=module_name,
        started_at=started_at,
        duration_ms=5,
        verdict=Verdict(level=VerdictLevel.SKIPPED, headline=f"{module_name}: dry-run stub"),
        metrics={},
        artefacts=StubArtefact(),
        recommendations=[],
        cost_usd=0.0,
    )


def run_scan_dry(context: ScanContext, *, modules: list[str] | None = None) -> ScanResult:
    run_state = build_run_state(context.config)
    ordered_modules = modules or list(DEFAULT_MODULE_ORDER)
    if context.config.judge is not None and "judge" not in ordered_modules:
        ordered_modules.append("judge")

    module_results: dict[str, ModuleResult[Any]] = {}
    for module_name in ordered_modules:
        started = datetime.now(timezone.utc)
        if module_name == "chunking":
            analyzer = ChunkingAnalyzer()
            if analyzer.supports(context):
                result = asyncio.run(analyzer.run(context))
            else:
                result = _stub_module_result(module_name, started)
        elif module_name == "embedding":
            analyzer = EmbeddingBenchmarker()
            if analyzer.supports(context):
                result = asyncio.run(analyzer.run(context))
            else:
                result = _stub_module_result(module_name, started)
        elif module_name == "vectordb":
            analyzer = VectorDBProfiler()
            if analyzer.supports(context):
                result = asyncio.run(analyzer.run(context))
            else:
                result = _stub_module_result(module_name, started)
        elif module_name == "retrieval":
            analyzer = RetrievalScorer()
            if analyzer.supports(context):
                result = asyncio.run(analyzer.run(context))
            else:
                result = _stub_module_result(module_name, started)
        elif module_name == "reranker":
            analyzer = RerankerImpactAnalyzer()
            if analyzer.supports(context):
                result = asyncio.run(analyzer.run(context))
            else:
                result = _stub_module_result(module_name, started)
        elif module_name == "judge":
            analyzer = JudgeEvaluator()
            if analyzer.supports(context):
                result = asyncio.run(analyzer.run(context))
            else:
                result = _stub_module_result(module_name, started)
        else:
            result = _stub_module_result(module_name, started)
        module_results[module_name] = result
        apply_recommendations(run_state, result.recommendations)

    total_duration_ms = sum(result.duration_ms for result in module_results.values())
    total_cost_usd = sum(result.cost_usd for result in module_results.values())

    return ScanResult(
        run_id=context.run_id,
        started_at=context.started_at,
        config_path=context.config_path,
        config_snapshot=context.config,
        context_summary={
            "n_documents": getattr(context.corpus, "n_docs", 0),
            "n_queries": len(context.queries),
            "modules": ordered_modules,
            "mode": "dry-run",
        },
        module_results=module_results,
        total_cost_usd=total_cost_usd,
        total_duration_ms=total_duration_ms,
    )
