from __future__ import annotations

import time
from collections import defaultdict
from contextlib import contextmanager

import numpy as np

from .models import LatencyBreakdown, LatencyStep


class LatencyStopwatch:
    def __init__(self) -> None:
        self._steps: dict[str, list[float]] = defaultdict(list)

    @contextmanager
    def step(self, name: str):
        started = time.perf_counter_ns()
        try:
            yield
        finally:
            elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000.0
            self._steps[name].append(elapsed_ms)

    def latest(self) -> dict[str, float]:
        return {name: values[-1] for name, values in self._steps.items() if values}

    def to_breakdown(self) -> LatencyBreakdown:
        means: dict[str, float] = {}
        p95s: dict[str, float] = {}
        for name, values in self._steps.items():
            if not values:
                continue
            arr = np.array(values, dtype="float64")
            means[name] = float(np.mean(arr))
            p95s[name] = float(np.percentile(arr, 95))
        total = sum(means.values())
        steps = [
            LatencyStep(
                name=name,
                avg_ms=means[name],
                p95_ms=p95s[name],
                step_share=(means[name] / total) if total > 0 else 0.0,
            )
            for name in means
        ]
        return LatencyBreakdown(total_avg_ms=total, steps=steps)
