from __future__ import annotations

from datetime import datetime, timezone

from justrag.core.results import ModuleResult, Recommendation, Verdict, VerdictLevel
from justrag.core.verdict import verdict_for

from .models import ChunkingArtefacts
from . import sweep


class ChunkingAnalyzer:
    name = "chunking"

    def supports(self, ctx) -> bool:
        return bool(sweep.HAS_FAISS and ctx.corpus and ctx.queries and ctx.ground_truth)

    def estimate_cost_usd(self, ctx) -> float:
        _ = ctx
        return 0.0

    async def run(self, ctx) -> ModuleResult[ChunkingArtefacts]:
        started_at = datetime.now(timezone.utc)
        runs, chunks_by_key, dup_by_key, dead_by_key = await sweep.evaluate_grid(ctx)
        best = sweep.select_best(runs)
        best_key = f"{best.params.strategy}:{best.params.chunk_size}:{best.params.overlap_pct}"

        quality_verdict = verdict_for("ndcg_at_5", best.ndcg_at_5, ctx.config.thresholds)
        deadzone_verdict = verdict_for("dead_zone_ratio", best.dead_zone_ratio, ctx.config.thresholds)
        max_level = max([quality_verdict.level, deadzone_verdict.level], key=lambda lv: _level_rank(lv.value))

        verdict = Verdict(
            level=VerdictLevel(max_level),
            headline=f"best chunking={best.params.strategy}/{best.params.chunk_size}/{best.params.overlap_pct}",
            metric="ndcg_at_5",
            value=best.ndcg_at_5,
        )
        overlap_impact, size_impact = sweep.impact_maps(runs)
        artefacts = ChunkingArtefacts(
            grid_results=runs,
            best=best,
            overlap_impact=overlap_impact,
            size_impact=size_impact,
            dead_zone_chunks=dead_by_key.get(best_key, []),
            duplicate_pairs=dup_by_key.get(best_key, []),
        )

        current_ndcg = next(
            (
                r.ndcg_at_5
                for r in runs
                if r.params.strategy == ctx.config.chunking.strategy
                and r.params.chunk_size == ctx.config.chunking.chunk_size
                and abs(r.params.overlap_pct - ctx.config.chunking.overlap_pct) < 1e-9
            ),
            best.ndcg_at_5,
        )
        current_recall = next(
            (
                r.recall_at_10
                for r in runs
                if r.params.strategy == ctx.config.chunking.strategy
                and r.params.chunk_size == ctx.config.chunking.chunk_size
                and abs(r.params.overlap_pct - ctx.config.chunking.overlap_pct) < 1e-9
            ),
            best.recall_at_10,
        )
        recommendation = Recommendation(
            module="chunking",
            summary=f"Set chunking to {best.params.strategy}/{best.params.chunk_size}/{best.params.overlap_pct}",
            rationale="This combination maximizes ndcg_at_5 while reducing dead zones in the fixture sweep.",
            config_patch={
                "/chunking/strategy": best.params.strategy,
                "/chunking/chunk_size": best.params.chunk_size,
                "/chunking/overlap_pct": best.params.overlap_pct,
            },
            expected_delta={
                "ndcg_at_5": best.ndcg_at_5 - current_ndcg,
                "recall_at_10": best.recall_at_10 - current_recall,
            },
            confidence=min(1.0, 0.5 + len(runs) * 0.02 + len(ctx.queries) * 0.01),
            requires_full_rerun=True,
        )

        # Populate scan context contracts for downstream modules.
        best_chunks = chunks_by_key.get(best_key, [])
        object.__setattr__(ctx, "chunk_store", {chunk.id: chunk for chunk in best_chunks})
        object.__setattr__(ctx, "chunking_best", best.params)

        return ModuleResult(
            module=self.name,
            started_at=started_at,
            duration_ms=sum(r.duration_ms for r in runs),
            verdict=verdict,
            metrics={
                "ndcg_at_5": best.ndcg_at_5,
                "recall_at_10": best.recall_at_10,
                "dead_zone_ratio": best.dead_zone_ratio,
            },
            artefacts=artefacts,
            recommendations=[recommendation],
            cost_usd=0.0,
        )


def _level_rank(level: str) -> int:
    return {"good": 0, "warning": 1, "critical": 2, "skipped": 3}.get(level, 0)
