from __future__ import annotations

from enum import Enum

from pydantic import BaseModel

from justrag.core.config import ThresholdsConfig
from justrag.core.results import Verdict, VerdictLevel


class Direction(str, Enum):
    HIGHER_BETTER = "higher_better"
    LOWER_BETTER = "lower_better"


class ThresholdSpec(BaseModel):
    metric: str
    direction: Direction
    good: float
    warning: float


def _spec_for(metric: str, thresholds: ThresholdsConfig) -> ThresholdSpec:
    mapping: dict[str, ThresholdSpec] = {
        "ndcg_at_5": ThresholdSpec(
            metric="ndcg_at_5",
            direction=Direction.HIGHER_BETTER,
            good=thresholds.ndcg_at_5_good,
            warning=thresholds.ndcg_at_5_warning,
        ),
        "recall_at_10": ThresholdSpec(
            metric="recall_at_10",
            direction=Direction.HIGHER_BETTER,
            good=thresholds.recall_at_10_good,
            warning=thresholds.recall_at_10_warning,
        ),
        "hallucination_rate": ThresholdSpec(
            metric="hallucination_rate",
            direction=Direction.LOWER_BETTER,
            good=thresholds.hallucination_rate_good,
            warning=thresholds.hallucination_rate_warning,
        ),
        "dead_zone_ratio": ThresholdSpec(
            metric="dead_zone_ratio",
            direction=Direction.LOWER_BETTER,
            good=thresholds.dead_zone_good,
            warning=thresholds.dead_zone_warning,
        ),
        "ann_recall": ThresholdSpec(
            metric="ann_recall",
            direction=Direction.HIGHER_BETTER,
            good=thresholds.ann_recall_good,
            warning=thresholds.ann_recall_warning,
        ),
        "mrr": ThresholdSpec(
            metric="mrr",
            direction=Direction.HIGHER_BETTER,
            good=thresholds.mrr_good,
            warning=thresholds.mrr_warning,
        ),
        "p95_warm_ms": ThresholdSpec(
            metric="p95_warm_ms",
            direction=Direction.LOWER_BETTER,
            good=thresholds.p95_warm_ms_good,
            warning=thresholds.p95_warm_ms_warning,
        ),
        "faithfulness": ThresholdSpec(
            metric="faithfulness",
            direction=Direction.HIGHER_BETTER,
            good=thresholds.faithfulness_good,
            warning=thresholds.faithfulness_warning,
        ),
        "context_utilization": ThresholdSpec(
            metric="context_utilization",
            direction=Direction.HIGHER_BETTER,
            good=thresholds.context_utilization_good,
            warning=thresholds.context_utilization_warning,
        ),
        "answer_correctness": ThresholdSpec(
            metric="answer_correctness",
            direction=Direction.HIGHER_BETTER,
            good=thresholds.answer_correctness_good,
            warning=thresholds.answer_correctness_warning,
        ),
    }
    if metric not in mapping:
        raise KeyError(f"Unknown metric for verdict: {metric}")
    return mapping[metric]


def verdict_for(metric: str, value: float, thresholds: ThresholdsConfig) -> Verdict:
    spec = _spec_for(metric, thresholds)
    if spec.direction == Direction.HIGHER_BETTER:
        if value >= spec.good:
            level = VerdictLevel.GOOD
            threshold = spec.good
        elif value >= spec.warning:
            level = VerdictLevel.WARNING
            threshold = spec.warning
        else:
            level = VerdictLevel.CRITICAL
            threshold = spec.warning
    else:
        if value <= spec.good:
            level = VerdictLevel.GOOD
            threshold = spec.good
        elif value <= spec.warning:
            level = VerdictLevel.WARNING
            threshold = spec.warning
        else:
            level = VerdictLevel.CRITICAL
            threshold = spec.warning

    return Verdict(
        level=level,
        headline=f"{metric}: {value:.3f}",
        metric=metric,
        value=value,
        threshold=threshold,
    )
