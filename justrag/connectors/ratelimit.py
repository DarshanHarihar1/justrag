from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import Awaitable, Callable
from typing import TypeVar

T = TypeVar("T")


class FixedWindowRateLimiter:
    def __init__(self, *, max_calls: int, per_seconds: float) -> None:
        self.max_calls = max_calls
        self.per_seconds = per_seconds
        self._calls: deque[float] = deque()
        self._lock = asyncio.Lock()

    async def run(self, fn: Callable[[], Awaitable[T]]) -> T:
        async with self._lock:
            now = time.monotonic()
            while self._calls and now - self._calls[0] >= self.per_seconds:
                self._calls.popleft()
            if len(self._calls) >= self.max_calls:
                wait_for = self.per_seconds - (now - self._calls[0])
                if wait_for > 0:
                    await asyncio.sleep(wait_for)
            self._calls.append(time.monotonic())
        return await fn()
