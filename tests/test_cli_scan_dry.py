from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel
from typer.testing import CliRunner

from justrag.cli.app import app
from justrag.core.config import load_config
from justrag.core.dataset import GroundTruth, GroundTruthEntry, Query
from justrag.core.results import ModuleResult, ScanResult, Verdict, VerdictLevel


runner = CliRunner()


class _ArtefactStub(BaseModel):
    note: str = "ok"


def _fake_scan_result(run_id: str, config_path: Path) -> ScanResult:
    return ScanResult(
        run_id=run_id,
        config_snapshot=load_config(config_path),
        context_summary={"mode": "dry-run"},
        module_results={
            "chunking": ModuleResult(
                module="chunking",
                started_at=datetime.now(timezone.utc),
                duration_ms=1,
                verdict=Verdict(level=VerdictLevel.GOOD, headline="ok"),
                metrics={},
                artefacts=_ArtefactStub(),
            ),
            "embedding": ModuleResult(
                module="embedding",
                started_at=datetime.now(timezone.utc),
                duration_ms=1,
                verdict=Verdict(level=VerdictLevel.GOOD, headline="ok"),
                metrics={},
                artefacts=_ArtefactStub(),
            ),
            "vectordb": ModuleResult(
                module="vectordb",
                started_at=datetime.now(timezone.utc),
                duration_ms=1,
                verdict=Verdict(level=VerdictLevel.GOOD, headline="ok"),
                metrics={},
                artefacts=_ArtefactStub(),
            ),
            "retrieval": ModuleResult(
                module="retrieval",
                started_at=datetime.now(timezone.utc),
                duration_ms=1,
                verdict=Verdict(level=VerdictLevel.GOOD, headline="ok"),
                metrics={},
                artefacts=_ArtefactStub(),
            ),
            "reranker": ModuleResult(
                module="reranker",
                started_at=datetime.now(timezone.utc),
                duration_ms=1,
                verdict=Verdict(level=VerdictLevel.GOOD, headline="ok"),
                metrics={},
                artefacts=_ArtefactStub(),
            ),
        },
        total_duration_ms=1,
    )


def test_scan_dry_cli_runs_with_fixture(tmp_path: Path, monkeypatch) -> None:
    fixture_root = Path("tests/fixtures/phase3").resolve()
    output_dir = tmp_path / "out"
    monkeypatch.setattr(
        "justrag.cli.scan.run_scan_dry",
        lambda context, modules=None: _fake_scan_result(context.run_id, fixture_root / "justrag.yaml"),
    )
    result = runner.invoke(
        app,
        [
            "scan",
            "-c",
            str(fixture_root / "justrag.yaml"),
            "-o",
            str(output_dir),
        ],
    )
    assert result.exit_code == 0
    assert "dry scan completed" in result.stdout
    assert "modules=chunking,embedding,vectordb,retrieval,reranker" in result.stdout
    assert "language=" in result.stdout

    scan_result_path = output_dir / "scan_result.json"
    assert scan_result_path.exists()
    payload = json.loads(scan_result_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    assert "chunking" in payload["modules"]

    module_results_dir = output_dir / "module_results"
    assert module_results_dir.exists()
    assert (module_results_dir / "chunking.json").exists()
    assert (module_results_dir / "retrieval.json").exists()
    assert (output_dir / "ci.json").exists()
    assert (output_dir / "terminal_summary.txt").exists()
    assert (output_dir / "justrag_report.html").exists()


def test_scan_dry_cli_generates_synth_queries(tmp_path: Path, monkeypatch) -> None:
    source_fixture_root = Path("tests/fixtures/phase10").resolve()
    fixture_root = tmp_path / "phase10"
    shutil.copytree(source_fixture_root, fixture_root)
    output_dir = tmp_path / "out"

    async def fake_generate(corpus, cfg, *, out_queries, out_gt, n=None):
        queries = [Query(id="q1", text="What codename is in the fixture text?")]
        gt = GroundTruth(
            entries={
                "q1": GroundTruthEntry(
                    query_id="q1",
                    relevant_chunk_ids=[f"{corpus.documents[0].id}:0"],
                    relevant_doc_ids=[corpus.documents[0].id],
                    answer="Atlas",
                    relevance_grades={f"{corpus.documents[0].id}:0": 1},
                )
            }
        )
        out_queries.write_text(
            json.dumps([query.model_dump(mode="json") for query in queries], indent=2),
            encoding="utf-8",
        )
        out_gt.write_text(
            json.dumps(
                {
                    "q1": {
                        "relevant_chunk_ids": [f"{corpus.documents[0].id}:0"],
                        "relevant_doc_ids": [corpus.documents[0].id],
                        "answer": "Atlas",
                        "relevance_grades": {f"{corpus.documents[0].id}:0": 1},
                    }
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return queries, gt

    monkeypatch.setattr("justrag.cli.scan.generate_synth", fake_generate)
    monkeypatch.setattr(
        "justrag.cli.scan.run_scan_dry",
        lambda context, modules=None: _fake_scan_result(context.run_id, fixture_root / "justrag.yaml"),
    )

    result = runner.invoke(
        app,
        [
            "scan",
            "-c",
            str(fixture_root / "justrag.yaml"),
            "-o",
            str(output_dir),
        ],
    )
    assert result.exit_code == 0
    assert "dry scan completed" in result.stdout
    assert "generated_queries=" in result.stdout
    assert "generated_ground_truth=" in result.stdout
    assert (fixture_root / "queries.json").exists()
    assert (fixture_root / "gt.json").exists()
    assert (output_dir / "ci.json").exists()
    assert (output_dir / "justrag_report.html").exists()
