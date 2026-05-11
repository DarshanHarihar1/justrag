from __future__ import annotations

import time
from collections.abc import Awaitable, Callable

import numpy as np

from .models import LatencyMeasurement


async def measure_latency(
    fn: Callable[[list[float]], Awaitable[object]],
    queries: list[list[float]],
    *,
    warmup: int = 20,
) -> LatencyMeasurement:
    if not queries:
        return LatencyMeasurement(p50_ms=0.0, p95_ms=0.0, p99_ms=0.0, mean_ms=0.0, n_queries=0)

    for idx in range(min(warmup, len(queries))):
        await fn(queries[idx % len(queries)])

    samples: list[float] = []
    for query in queries:
        started = time.perf_counter_ns()
        await fn(query)
        elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000.0
        samples.append(elapsed_ms)

    arr = np.array(samples, dtype="float64")
    return LatencyMeasurement(
        p50_ms=float(np.percentile(arr, 50)),
        p95_ms=float(np.percentile(arr, 95)),
        p99_ms=float(np.percentile(arr, 99)),
        mean_ms=float(np.mean(arr)),
        n_queries=len(samples),
    )
