from __future__ import annotations

import os
from pathlib import Path
from typing import TextIO

from justrag.core.results import ModuleResult, ScanResult, VerdictLevel

_SYMBOLS = {
    VerdictLevel.GOOD: "✓",
    VerdictLevel.WARNING: "⚠",
    VerdictLevel.CRITICAL: "✗",
    VerdictLevel.SKIPPED: "-",
}

_ANSI = {
    VerdictLevel.GOOD: "\x1b[32m",
    VerdictLevel.WARNING: "\x1b[33m",
    VerdictLevel.CRITICAL: "\x1b[31m",
    VerdictLevel.SKIPPED: "\x1b[2m",
}


class TerminalRunReporter:
    def __init__(self, stream: TextIO, *, quiet: bool = False) -> None:
        self._stream = stream
        self._quiet = quiet
        self._cost_usd = 0.0

    def on_module_start(self, module: str, total: int) -> None:
        if not self._quiet:
            self._stream.write(f"[{module}] start ({total} stages)\n")

    def on_stage_progress(self, module: str, advance: int = 1) -> None:
        if not self._quiet:
            self._stream.write(f"[{module}] +{advance}\n")

    def on_module_end(self, result: ModuleResult) -> None:
        line = self._module_line(result)
        self._stream.write(f"{line}\n")

    def on_cost_update(self, usd_total: float) -> None:
        self._cost_usd = usd_total
        if not self._quiet:
            self._stream.write(f"cost=${usd_total:.4f}\n")

    async def render(self, result: ScanResult, *, output: Path) -> Path:
        output.parent.mkdir(parents=True, exist_ok=True)
        lines = self._quiet_lines(result) if self._quiet else self._summary_lines(result)
        text = "\n".join(lines) + "\n"
        output.write_text(text, encoding="utf-8")
        self._stream.write(text)
        return output

    def _module_line(self, result: ModuleResult) -> str:
        symbol = _SYMBOLS[result.verdict.level]
        level = result.verdict.level.value
        metric_kv = next(iter(result.metrics.items()), ("-", 0.0))
        body = f"{result.module}: {level} ({metric_kv[0]}={metric_kv[1]})"
        if os.getenv("NO_COLOR") == "1":
            return f"{symbol} {body}"
        return f"{_ANSI[result.verdict.level]}{symbol}\x1b[0m {body}"

    def _summary_lines(self, result: ScanResult) -> list[str]:
        header = f"justrag Diagnostic Report - run {result.run_id}"
        corpus = result.config_snapshot.corpus.path
        q_n = result.context_summary.get("n_queries", 0)
        lines = [header, f"Corpus: {corpus}", f"Queries: {q_n}", "Module Verdicts:"]
        for module in result.module_results.values():
            lines.append(self._module_line(module))
        lines.append(f"total_cost_usd={result.total_cost_usd:.4f}")
        lines.append(f"ci_status={result.ci_status or 'pass'}")
        return lines

    def _quiet_lines(self, result: ScanResult) -> list[str]:
        return [self._module_line(module) for module in result.module_results.values()]
