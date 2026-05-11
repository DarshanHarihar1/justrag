from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel
from typer.testing import CliRunner

from justrag.cli.app import app
from justrag.core.config import load_config
from justrag.core.results import ModuleResult, ScanResult, Verdict, VerdictLevel


runner = CliRunner()


class _ArtefactStub(BaseModel):
    ok: bool = True


def test_report_command_renders_ci_and_terminal(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config(Path("tests/fixtures/phase3/justrag.yaml").resolve())
    module = ModuleResult(
        module="chunking",
        started_at=datetime.now(timezone.utc),
        duration_ms=1,
        verdict=Verdict(level=VerdictLevel.GOOD, headline="ok"),
        metrics={"ndcg_at_5": 0.9},
        artefacts=_ArtefactStub(),
    )
    scan_result = ScanResult(
        run_id="rpt-1",
        config_snapshot=cfg,
        context_summary={"n_queries": 1, "n_documents": 1},
        module_results={"chunking": module},
        total_cost_usd=0.0,
        total_duration_ms=1,
        ci_status="pass",
        failed_thresholds=[],
    )
    (out_dir / "scan_result.json").write_text(scan_result.model_dump_json(indent=2), encoding="utf-8")
    result = runner.invoke(app, ["report", "-o", str(out_dir)])
    assert result.exit_code == 0
    assert (out_dir / "ci.json").exists()
    assert (out_dir / "terminal_summary.txt").exists()
    assert (out_dir / "justrag_report.html").exists()
