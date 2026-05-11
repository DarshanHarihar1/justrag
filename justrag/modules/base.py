from __future__ import annotations

from typing import Protocol

from justrag.core.results import ModuleResult, ScanContext


class DiagnosticModule(Protocol):
    name: str

    def supports(self, ctx: ScanContext) -> bool:
        ...

    def estimate_cost_usd(self, ctx: ScanContext) -> float:
        ...

    async def run(self, ctx: ScanContext) -> ModuleResult:
        ...
