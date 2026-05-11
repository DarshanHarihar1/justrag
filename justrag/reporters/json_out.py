from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from justrag._version import __version__
from justrag.core.results import ScanResult


class JsonReporter:
    name = "json"
    schema_version = 1

    async def render(self, result: ScanResult, *, output: Path) -> Path:
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = self._payload(result)
        output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return output

    async def render_ci(self, result: ScanResult, *, output: Path) -> Path:
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "status": result.ci_status or "pass",
            "failed_thresholds": [ft.model_dump(mode="json") for ft in result.failed_thresholds],
            "verdicts": {name: module.verdict.level.value for name, module in result.module_results.items()},
        }
        output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return output

    def _payload(self, result: ScanResult) -> dict[str, Any]:
        cfg = result.config_snapshot
        cfg_json = cfg.model_dump_json()
        config_hash = hashlib.sha256(cfg_json.encode("utf-8")).hexdigest()
        started_at = result.started_at or datetime.now(timezone.utc)
        corpus_summary = {
            "path": str(cfg.corpus.path),
            "n_documents": int(result.context_summary.get("n_documents", 0)),
            "language": str(result.context_summary.get("detected_language", "unknown")),
        }
        query_source = "user" if cfg.evaluation.queries else "synth"
        queries_summary = {
            "n": int(result.context_summary.get("n_queries", 0)),
            "source": query_source,
        }
        modules = {}
        for name, module in result.module_results.items():
            modules[name] = {
                "verdict": module.verdict.model_dump(mode="json"),
                "metrics": module.metrics,
                "duration_ms": module.duration_ms,
                "cost_usd": module.cost_usd,
                "warnings": [warning.model_dump(mode="json") for warning in module.warnings],
                "recommendations": [rec.model_dump(mode="json") for rec in module.recommendations],
            }
        return {
            "schema_version": self.schema_version,
            "justrag_version": __version__,
            "run_id": result.run_id,
            "started_at": started_at.isoformat(),
            "duration_ms": result.total_duration_ms,
            "config_path": str(result.config_path or ""),
            "config_hash": f"sha256:{config_hash}",
            "corpus": corpus_summary,
            "queries": queries_summary,
            "ci_status": result.ci_status or "pass",
            "failed_thresholds": [ft.model_dump(mode="json") for ft in result.failed_thresholds],
            "modules": modules,
            "total_cost_usd": result.total_cost_usd,
            "warnings": [warning.model_dump(mode="json") for warning in result.overall_warnings],
        }
