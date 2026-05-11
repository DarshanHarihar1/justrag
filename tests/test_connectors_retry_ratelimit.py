from __future__ import annotations

import asyncio
import time

import pytest

from justrag.core.errors import ConnectorError
from justrag.connectors.ratelimit import FixedWindowRateLimiter
from justrag.connectors.retry import with_retry


def test_with_retry_recovers_transient_failure() -> None:
    state = {"attempts": 0}

    async def flaky() -> int:
        state["attempts"] += 1
        if state["attempts"] < 2:
            raise RuntimeError("transient")
        return 7

    value = asyncio.run(with_retry(flaky, retries=2, delay_seconds=0.0))
    assert value == 7
    assert state["attempts"] == 2


def test_rate_limiter_runs_function() -> None:
    limiter = FixedWindowRateLimiter(max_calls=2, per_seconds=0.1)

    async def run_calls() -> list[int]:
        values: list[int] = []

        async def one(v: int) -> int:
            return v

        values.append(await limiter.run(lambda: one(1)))
        values.append(await limiter.run(lambda: one(2)))
        return values

    result = asyncio.run(run_calls())
    assert result == [1, 2]


def test_with_retry_retries_connector_error() -> None:
    state = {"attempts": 0}

    async def flaky_connector() -> int:
        state["attempts"] += 1
        if state["attempts"] < 3:
            raise ConnectorError("provider 429", code="connector.http.429")
        return 11

    value = asyncio.run(with_retry(flaky_connector, retries=3, delay_seconds=0.0))
    assert value == 11
    assert state["attempts"] == 3


def test_with_retry_exhaustion_raises_connector_error() -> None:
    async def always_fail() -> int:
        raise ConnectorError("provider 500", code="connector.http.500")

    with pytest.raises(ConnectorError):
        asyncio.run(with_retry(always_fail, retries=1, delay_seconds=0.0))


def test_rate_limiter_throttles_when_window_exceeded() -> None:
    limiter = FixedWindowRateLimiter(max_calls=1, per_seconds=0.05)

    async def call_twice() -> list[int]:
        async def one(v: int) -> int:
            return v

        first = await limiter.run(lambda: one(1))
        second = await limiter.run(lambda: one(2))
        return [first, second]

    started = time.monotonic()
    result = asyncio.run(call_twice())
    elapsed = time.monotonic() - started
    assert result == [1, 2]
    assert elapsed >= 0.045
