from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path

from jsonschema import validate
from pydantic import BaseModel

from justrag.core.config import load_config
from justrag.core.results import FailedThreshold, ModuleResult, ScanResult, Verdict, VerdictLevel
from justrag.reporters.json_out import JsonReporter


class _ArtefactStub(BaseModel):
    ok: bool = True


def _build_result() -> ScanResult:
    fixture_root = Path("tests/fixtures/phase3").resolve()
    cfg = load_config(fixture_root / "justrag.yaml")
    module = ModuleResult(
        module="chunking",
        started_at=datetime.now(timezone.utc),
        duration_ms=10,
        verdict=Verdict(level=VerdictLevel.WARNING, headline="chunking warning", metric="ndcg_at_5", value=0.62),
        metrics={"ndcg_at_5": 0.62},
        artefacts=_ArtefactStub(),
        cost_usd=0.01,
    )
    return ScanResult(
        run_id="run-1",
        started_at=datetime.now(timezone.utc),
        config_path=fixture_root / "justrag.yaml",
        config_snapshot=cfg,
        context_summary={"n_documents": 1, "n_queries": 1, "detected_language": "en"},
        module_results={"chunking": module},
        ci_status="fail",
        failed_thresholds=[
            FailedThreshold(module="chunking", metric="ndcg_at_5", value=0.62, threshold=0.8)
        ],
        total_cost_usd=0.01,
        total_duration_ms=10,
    )


def test_json_reporter_emits_schema_valid_payload(tmp_path: Path) -> None:
    reporter = JsonReporter()
    result = _build_result()
    out = tmp_path / "scan_result.json"
    ci_out = tmp_path / "ci.json"
    asyncio.run(reporter.render(result, output=out))
    asyncio.run(reporter.render_ci(result, output=ci_out))

    payload = json.loads(out.read_text(encoding="utf-8"))
    schema = json.loads(
        Path("justrag/reporters/schemas/scan_result.v1.json").read_text(encoding="utf-8")
    )
    validate(instance=payload, schema=schema)
    assert payload["config_path"].endswith("tests\\fixtures\\phase3\\justrag.yaml")
    assert "started_at" in payload
    ci = json.loads(ci_out.read_text(encoding="utf-8"))
    assert ci["status"] == "fail"
    assert ci["failed_thresholds"] == [
        {"module": "chunking", "metric": "ndcg_at_5", "value": 0.62, "threshold": 0.8}
    ]
    assert ci["verdicts"]["chunking"] == "warning"
