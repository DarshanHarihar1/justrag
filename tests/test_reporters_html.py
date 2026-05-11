from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path

from justrag.core.config import load_config
from justrag.core.results import ModuleResult, ScanResult, Verdict, VerdictLevel
from justrag.modules.retrieval.models import (
    FailureCluster,
    LatencyBreakdown,
    ModeMetrics,
    QueryTrace,
    RetrievalArtefacts,
    RetrievalMode,
    RetrievedChunk,
)
from justrag.reporters.html import HtmlReporter


def _scan_result_with_traces() -> ScanResult:
    cfg = load_config(Path("tests/fixtures/phase3/justrag.yaml").resolve())
    trace = QueryTrace(
        query_id="q1",
        query_text="What was the 2023 revenue figure?",
        mode=RetrievalMode.DENSE,
        retrieved=[
            RetrievedChunk(
                chunk_id="chunk-1",
                score=0.9,
                rank=1,
                text="Revenue in 2023 was 12.5M USD.",
                source="annual_report_2023.txt",
            )
        ],
        relevant_chunk_ids=["chunk-1"],
        relevant_chunk_text={"chunk-1": "Revenue in 2023 was 12.5M USD."},
        metrics={"recall_at_10": 1.0},
        latency={"total_ms": 10.0},
    )
    artefacts = RetrievalArtefacts(
        primary_mode=RetrievalMode.DENSE,
        per_mode_metrics={RetrievalMode.DENSE: ModeMetrics(ndcg_at_5=1.0, recall_at_10=1.0, rr=1.0)},
        latency_breakdown=LatencyBreakdown(total_avg_ms=10.0, steps=[]),
        n_zero_recall=0,
        failure_clusters=[FailureCluster(pattern="other", n_queries=0, sample_query_ids=[], suggested_action="")],
        traces=[trace, trace, trace],
        best_mode=RetrievalMode.DENSE,
    )
    module = ModuleResult(
        module="retrieval",
        started_at=datetime.now(timezone.utc),
        duration_ms=50,
        verdict=Verdict(level=VerdictLevel.GOOD, headline="ok"),
        metrics={"recall_at_10": 1.0},
        artefacts=artefacts,
    )
    return ScanResult(
        run_id="html-1",
        started_at=datetime.now(timezone.utc),
        config_path=Path("tests/fixtures/phase3/justrag.yaml").resolve(),
        config_snapshot=cfg,
        context_summary={"n_queries": 3},
        module_results={"retrieval": module},
        total_duration_ms=50,
    )


def test_html_reporter_renders_sections_and_debugger(tmp_path: Path) -> None:
    result = _scan_result_with_traces()
    reporter = HtmlReporter(max_traces=2, redact_text=False)
    out = tmp_path / "justrag_report.html"
    asyncio.run(reporter.render(result, output=out))
    html = out.read_text(encoding="utf-8")
    assert "<h2>Module Verdicts</h2>" in html
    assert "<h2>Visual Query Debugger</h2>" in html
    assert "<h2>Latency Budget</h2>" in html
    assert "<h2>Dead Zone</h2>" in html
    assert "<h2>Connector Activity</h2>" in html
    assert "<h2>Appendix</h2>" in html
    assert 'id="filter-pattern"' in html
    assert "Showing first 2 of 3 traces." in html
    assert "debugger-traces" in html
    assert "{{" not in html


def test_html_reporter_redacts_text(tmp_path: Path) -> None:
    result = _scan_result_with_traces()
    reporter = HtmlReporter(max_traces=10, redact_text=True)
    out = tmp_path / "justrag_report.html"
    asyncio.run(reporter.render(result, output=out))
    html = out.read_text(encoding="utf-8")
    assert "<redacted:" in html
    assert "12.5M USD" not in html
