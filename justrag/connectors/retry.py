from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import TypeVar

from justrag.core.errors import ConnectorError

T = TypeVar("T")


async def with_retry(
    fn: Callable[[], Awaitable[T]],
    *,
    retries: int = 2,
    delay_seconds: float = 0.2,
) -> T:
    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        try:
            return await fn()
        except ConnectorError as exc:
            last_exc = exc
            if attempt == retries:
                break
            await asyncio.sleep(delay_seconds * (2**attempt))
        except Exception as exc:  # pragma: no cover - branch depends on provider runtime
            last_exc = exc
            if attempt == retries:
                break
            await asyncio.sleep(delay_seconds * (2**attempt))
    raise ConnectorError(
        "Connector operation failed after retries.",
        code="connector.retry.exhausted",
        remediation=str(last_exc) if last_exc else None,
    )
