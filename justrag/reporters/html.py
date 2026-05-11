from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape

from justrag.core.results import ScanResult


class HtmlReporter:
    name = "html"

    def __init__(self, *, max_traces: int = 5000, redact_text: bool = False) -> None:
        self._max_traces = max(1, max_traces)
        self._redact_text = redact_text

    async def render(self, result: ScanResult, *, output: Path) -> Path:
        output.parent.mkdir(parents=True, exist_ok=True)
        context = self._build_context(result)
        html = self._render_template(context)
        output.write_text(html, encoding="utf-8")
        return output

    def _render_template(self, context: dict[str, Any]) -> str:
        template_root = Path(__file__).parent / "templates"
        static_root = Path(__file__).parent / "static"
        env = Environment(
            loader=FileSystemLoader(str(template_root)),
            autoescape=select_autoescape(["html", "xml"]),
        )
        template = env.get_template("base.html.j2")
        css = (static_root / "styles.css").read_text(encoding="utf-8")
        js = (static_root / "visual-debugger.js").read_text(encoding="utf-8")
        return template.render(**context, inline_css=css, inline_js=js)

    def _build_context(self, result: ScanResult) -> dict[str, Any]:
        module_cards = []
        for name, mr in result.module_results.items():
            module_cards.append(
                {
                    "name": name,
                    "level": mr.verdict.level.value,
                    "headline": mr.verdict.headline,
                    "metrics": mr.metrics,
                }
            )
        recommendations = []
        for mr in result.module_results.values():
            for rec in mr.recommendations:
                recommendations.append(
                    {
                        "module": rec.module,
                        "summary": rec.summary,
                        "rationale": rec.rationale,
                    }
                )
        traces = self._collect_traces(result)
        total = len(traces)
        truncated = total > self._max_traces
        traces = traces[: self._max_traces]
        failure_patterns = sorted({str(trace.get("diagnosis") or "other") for trace in traces})
        if self._redact_text:
            traces = [self._redact_trace(trace) for trace in traces]
        traces_json = json.dumps(traces, ensure_ascii=True)
        latency_steps = self._latency_steps(result)
        dead_zone_chunks = self._dead_zone_chunks(result)
        connector_activity = self._connector_activity(result)
        return {
            "run_id": result.run_id,
            "corpus_path": str(result.config_snapshot.corpus.path),
            "n_queries": int(result.context_summary.get("n_queries", 0)),
            "ci_status": result.ci_status or "pass",
            "module_cards": module_cards,
            "recommendations": recommendations,
            "debugger_traces_json": traces_json,
            "debugger_total_traces": total,
            "debugger_truncated": truncated,
            "debugger_visible_traces": len(traces),
            "debugger_failure_patterns": failure_patterns,
            "redacted": self._redact_text,
            "latency_steps": latency_steps,
            "dead_zone_chunks": dead_zone_chunks,
            "connector_activity": connector_activity,
            "config_snapshot_json": json.dumps(result.config_snapshot.model_dump(mode="json"), indent=2),
            "context_summary_json": json.dumps(result.context_summary, indent=2),
        }

    def _collect_traces(self, result: ScanResult) -> list[dict[str, Any]]:
        retrieval = result.module_results.get("retrieval")
        if retrieval is None:
            return []
        artefacts = retrieval.artefacts
        if not hasattr(artefacts, "traces"):
            return []
        traces = getattr(artefacts, "traces")
        out: list[dict[str, Any]] = []
        for trace in traces:
            if hasattr(trace, "model_dump"):
                record = trace.model_dump(mode="json")
                record["failure_pattern"] = str(record.get("diagnosis") or "other")
                out.append(record)
            elif isinstance(trace, dict):
                record = dict(trace)
                record["failure_pattern"] = str(record.get("diagnosis") or "other")
                out.append(record)
        return out

    def _redact_trace(self, trace: dict[str, Any]) -> dict[str, Any]:
        redacted = dict(trace)
        redacted["query_text"] = self._mask(str(trace.get("query_text", "")))
        retrieved = []
        for chunk in trace.get("retrieved", []):
            chunk_dict = dict(chunk)
            chunk_dict["text"] = self._mask(str(chunk.get("text", "")))
            retrieved.append(chunk_dict)
        redacted["retrieved"] = retrieved
        rel_text = trace.get("relevant_chunk_text", {})
        redacted["relevant_chunk_text"] = {k: self._mask(str(v)) for k, v in rel_text.items()}
        return redacted

    def _latency_steps(self, result: ScanResult) -> list[dict[str, Any]]:
        retrieval = result.module_results.get("retrieval")
        if retrieval is None:
            return []
        artefacts = retrieval.artefacts
        if not hasattr(artefacts, "latency_breakdown"):
            return []
        breakdown = getattr(artefacts, "latency_breakdown")
        if hasattr(breakdown, "steps"):
            steps = []
            for step in breakdown.steps:
                if hasattr(step, "model_dump"):
                    steps.append(step.model_dump(mode="json"))
            return steps
        return []

    def _dead_zone_chunks(self, result: ScanResult) -> list[str]:
        chunking = result.module_results.get("chunking")
        if chunking is None:
            return []
        artefacts = chunking.artefacts
        if hasattr(artefacts, "dead_zone_chunks"):
            return list(getattr(artefacts, "dead_zone_chunks"))
        return []

    def _connector_activity(self, result: ScanResult) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for name, module in result.module_results.items():
            items.append(
                {
                    "module": name,
                    "cost_usd": module.cost_usd,
                    "duration_ms": module.duration_ms,
                    "warning_count": len(module.warnings),
                }
            )
        return items

    @staticmethod
    def _mask(value: str) -> str:
        digest = hashlib.sha1(value.encode("utf-8")).hexdigest()[:12]
        return f"<redacted:{digest}>"
