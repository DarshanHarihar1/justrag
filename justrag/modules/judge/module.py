from __future__ import annotations

from datetime import datetime, timezone

from justrag.core.errors import ModuleError
from justrag.core.results import ModuleResult, Recommendation, Verdict, Warning
from justrag.core.verdict import verdict_for

from .correctness import score_correctness
from .crossref import compute as crossref_compute
from .faithfulness import score_faithfulness
from .generation import generate_answers, load_answers_jsonl
from .hallucination import is_hallucination
from .models import JudgeArtefacts, JudgeQueryResult
from .report import aggregate_scores, select_examples
from .utilization import score_utilization


class JudgeEvaluator:
    name = "judge"

    def supports(self, ctx) -> bool:
        return ctx.config.judge is not None

    def estimate_cost_usd(self, ctx) -> float:
        _ = ctx
        return 0.0

    async def run(self, ctx) -> ModuleResult[JudgeArtefacts]:
        started_at = datetime.now(timezone.utc)
        judge_cfg = ctx.config.judge
        if judge_cfg is None:
            raise ModuleError(
                "Judge module requires judge config.",
                code="judge.config.missing",
                remediation="Set judge section in config or disable module.",
            )

        warnings: list[Warning] = []
        traces = list(ctx.scratch.get("retrieval_traces") or [])
        answers_source: str
        if judge_cfg.answers_file is not None:
            answers, warnings_from_loader = load_answers_jsonl(judge_cfg.answers_file, retrieval_traces=traces, chunk_store=ctx.chunk_store)
            warnings.extend(warnings_from_loader)
            answers_source = "user_supplied"
        else:
            answers = generate_answers(ctx.queries, traces)
            answers_source = "generated"

        gt_map = ctx.ground_truth.entries if ctx.ground_truth else {}
        for answer in answers:
            entry = gt_map.get(answer.query_id)
            answer.ground_truth_answer = entry.answer if entry else None

        if not answers:
            raise ModuleError(
                "No valid answers available for judge evaluation.",
                code="judge.no_valid_answers",
                remediation="Provide judge.answers_file rows or retrieval traces for generation mode.",
            )

        per_query: list[JudgeQueryResult] = []
        for answer in answers:
            faith = score_faithfulness(answer) if "faithfulness" in judge_cfg.metrics else None
            corr = score_correctness(answer) if "correctness" in judge_cfg.metrics else None
            util = score_utilization(answer) if "context_utilization" in judge_cfg.metrics else None
            per_query.append(
                JudgeQueryResult(
                    query_id=answer.query_id,
                    faithfulness=faith,
                    correctness=corr,
                    utilization=util,
                    is_hallucination=is_hallucination(faith),
                    judge_model=judge_cfg.model,
                    judge_cost_usd=0.0,
                    judge_latency_ms=0,
                )
            )

        aggregate = aggregate_scores(per_query)
        retrieval_metrics = {
            trace.get("query_id"): {"recall_at_10": float((trace.get("metrics") or {}).get("recall_at_10", 0.0))}
            for trace in traces
        }
        crossref = crossref_compute(per_query, retrieval_metrics)
        examples = select_examples(per_query, answers, k=5)

        selected_metrics = {
            "faithfulness": aggregate.get("faithfulness", 0.0),
            "answer_correctness": aggregate.get("answer_correctness", 0.0),
            "context_utilization": aggregate.get("context_utilization", 0.0),
            "hallucination_rate": aggregate.get("hallucination_rate", 0.0),
        }
        verdicts = []
        for metric, value in selected_metrics.items():
            if metric == "answer_correctness" and "correctness" not in judge_cfg.metrics:
                continue
            if metric == "hallucination_rate" and "hallucination" not in judge_cfg.metrics:
                continue
            if metric == "faithfulness" and "faithfulness" not in judge_cfg.metrics:
                continue
            if metric == "context_utilization" and "context_utilization" not in judge_cfg.metrics:
                continue
            verdicts.append(verdict_for(metric, value, ctx.config.thresholds))
        final = max(verdicts, key=lambda v: v.level.value) if verdicts else verdict_for("faithfulness", 1.0, ctx.config.thresholds)

        recommendations: list[Recommendation] = []
        if aggregate["hallucination_rate"] > 0.10 and "low retrieval recall" in crossref.headline.lower():
            recommendations.append(
                Recommendation(
                    module=self.name,
                    summary="Hallucinations appear retrieval-driven",
                    rationale=crossref.headline,
                    config_patch={},
                    expected_delta={"hallucination_rate": -0.05},
                    confidence=0.7,
                    requires_full_rerun=False,
                )
            )
        if aggregate["context_utilization"] < 0.5:
            recommendations.append(
                Recommendation(
                    module=self.name,
                    summary="Low context utilization detected",
                    rationale="Most retrieved chunks are not referenced by final answers.",
                    config_patch={},
                    expected_delta={"context_utilization": 0.1},
                    confidence=0.65,
                    requires_full_rerun=False,
                )
            )

        artefacts = JudgeArtefacts(
            per_query=per_query,
            aggregate=aggregate,
            hallucination_examples=examples,
            crossref=crossref,
            answers_source=answers_source,
        )
        return ModuleResult(
            module=self.name,
            started_at=started_at,
            duration_ms=int((datetime.now(timezone.utc) - started_at).total_seconds() * 1000),
            verdict=Verdict(level=final.level, headline=crossref.headline, metric=final.metric, value=final.value, threshold=final.threshold),
            metrics=selected_metrics,
            artefacts=artefacts,
            warnings=warnings,
            recommendations=recommendations,
            cost_usd=0.0,
        )
