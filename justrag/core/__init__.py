"""Core package for shared contracts and runtime services."""

from justrag.core.config import JustragConfig, load_config, redacted_config_snapshot
from justrag.core.dataset import (
    GroundTruth,
    Query,
    load_corpus,
    load_ground_truth,
    load_queries,
    save_ground_truth,
    save_queries,
)
from justrag.core.errors import ConfigError, JustragError
from justrag.core.langdetect import detect_language
from justrag.core.metrics import (
    MetricBundle,
    aggregate,
    hit_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from justrag.core.results import CostEvent
from justrag.core.verdict import verdict_for


def run_scan_dry(*args, **kwargs):
    from justrag.core.orchestrator import run_scan_dry as _run_scan_dry

    return _run_scan_dry(*args, **kwargs)

__all__ = [
    "ConfigError",
    "CostEvent",
    "GroundTruth",
    "JustragConfig",
    "JustragError",
    "MetricBundle",
    "Query",
    "aggregate",
    "hit_at_k",
    "detect_language",
    "load_corpus",
    "load_config",
    "load_ground_truth",
    "load_queries",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
    "redacted_config_snapshot",
    "reciprocal_rank",
    "save_ground_truth",
    "save_queries",
    "run_scan_dry",
    "verdict_for",
]
