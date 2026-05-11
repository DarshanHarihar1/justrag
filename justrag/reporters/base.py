from __future__ import annotations

from pathlib import Path
from typing import Protocol

from justrag.core.results import ScanResult


class Reporter(Protocol):
    name: str

    async def render(self, result: ScanResult, *, output: Path) -> Path: ...
