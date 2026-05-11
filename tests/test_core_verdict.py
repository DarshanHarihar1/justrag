from __future__ import annotations

import pytest

from justrag.core.config import ThresholdsConfig
from justrag.core.results import VerdictLevel
from justrag.core.verdict import verdict_for


def test_verdict_higher_better_boundaries() -> None:
    thresholds = ThresholdsConfig(ndcg_at_5_good=0.8, ndcg_at_5_warning=0.6)
    assert verdict_for("ndcg_at_5", 0.8, thresholds).level == VerdictLevel.GOOD
    assert verdict_for("ndcg_at_5", 0.6, thresholds).level == VerdictLevel.WARNING
    assert verdict_for("ndcg_at_5", 0.4, thresholds).level == VerdictLevel.CRITICAL


def test_verdict_lower_better_boundaries() -> None:
    thresholds = ThresholdsConfig(hallucination_rate_good=0.05, hallucination_rate_warning=0.10)
    assert verdict_for("hallucination_rate", 0.05, thresholds).level == VerdictLevel.GOOD
    assert verdict_for("hallucination_rate", 0.10, thresholds).level == VerdictLevel.WARNING
    assert verdict_for("hallucination_rate", 0.30, thresholds).level == VerdictLevel.CRITICAL


def test_verdict_unknown_metric_raises() -> None:
    with pytest.raises(KeyError):
        verdict_for("unknown_metric", 0.5, ThresholdsConfig())


def test_verdict_supports_additional_canonical_metrics() -> None:
    thresholds = ThresholdsConfig()
    assert verdict_for("mrr", 0.8, thresholds).level == VerdictLevel.GOOD
    assert verdict_for("p95_warm_ms", 300.0, thresholds).level == VerdictLevel.CRITICAL
    assert verdict_for("faithfulness", 0.8, thresholds).level == VerdictLevel.WARNING
    assert verdict_for("context_utilization", 0.7, thresholds).level == VerdictLevel.GOOD
    assert verdict_for("answer_correctness", 0.7, thresholds).level == VerdictLevel.WARNING
