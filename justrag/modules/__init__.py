"""Diagnostic modules package."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from justrag.modules.chunking import ChunkingAnalyzer
    from justrag.modules.embedding import EmbeddingBenchmarker
    from justrag.modules.reranker import RerankerImpactAnalyzer
    from justrag.modules.judge import JudgeEvaluator
    from justrag.modules.retrieval import RetrievalScorer
    from justrag.modules.vectordb import VectorDBProfiler


def __getattr__(name: str):
    if name == "ChunkingAnalyzer":
        from justrag.modules.chunking import ChunkingAnalyzer

        return ChunkingAnalyzer
    if name == "EmbeddingBenchmarker":
        from justrag.modules.embedding import EmbeddingBenchmarker

        return EmbeddingBenchmarker
    if name == "VectorDBProfiler":
        from justrag.modules.vectordb import VectorDBProfiler

        return VectorDBProfiler
    if name == "RetrievalScorer":
        from justrag.modules.retrieval import RetrievalScorer

        return RetrievalScorer
    if name == "RerankerImpactAnalyzer":
        from justrag.modules.reranker import RerankerImpactAnalyzer

        return RerankerImpactAnalyzer
    if name == "JudgeEvaluator":
        from justrag.modules.judge import JudgeEvaluator

        return JudgeEvaluator
    raise AttributeError(name)

__all__ = [
    "ChunkingAnalyzer",
    "EmbeddingBenchmarker",
    "VectorDBProfiler",
    "RetrievalScorer",
    "RerankerImpactAnalyzer",
    "JudgeEvaluator",
]
