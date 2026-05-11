from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path

from pydantic import BaseModel

from justrag.core.config import load_config
from justrag.core.results import ModuleResult, ScanResult, Verdict, VerdictLevel
from justrag.reporters.terminal import TerminalRunReporter


class _ArtefactStub(BaseModel):
    note: str = "ok"


def _result() -> ScanResult:
    fixture_root = Path("tests/fixtures/phase3").resolve()
    cfg = load_config(fixture_root / "justrag.yaml")
    module = ModuleResult(
        module="retrieval",
        started_at=datetime.now(timezone.utc),
        duration_ms=12,
        verdict=Verdict(level=VerdictLevel.CRITICAL, headline="low recall", metric="recall_at_10", value=0.2),
        metrics={"recall_at_10": 0.2},
        artefacts=_ArtefactStub(),
    )
    return ScanResult(
        run_id="term-1",
        config_snapshot=cfg,
        context_summary={"n_queries": 4},
        module_results={"retrieval": module},
        total_duration_ms=12,
    )


def test_terminal_reporter_honors_no_color(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("NO_COLOR", "1")
    stream = StringIO()
    reporter = TerminalRunReporter(stream)
    out = tmp_path / "terminal_summary.txt"
    asyncio.run(reporter.render(_result(), output=out))
    text = stream.getvalue()
    assert "\x1b[" not in text
    assert "retrieval: critical" in text
    assert out.exists()


def test_terminal_reporter_quiet_mode(tmp_path: Path) -> None:
    stream = StringIO()
    reporter = TerminalRunReporter(stream, quiet=True)
    reporter.on_module_start("retrieval", 3)
    reporter.on_stage_progress("retrieval", 1)
    reporter.on_cost_update(1.5)
    out = tmp_path / "terminal_summary.txt"
    asyncio.run(reporter.render(_result(), output=out))
    text = stream.getvalue()
    assert "[retrieval] start" not in text
    assert "justrag Diagnostic Report" not in text
    assert "retrieval: critical" in text
