from __future__ import annotations

from justrag.core.results import Verdict, VerdictLevel


def combine_verdicts(first: Verdict, second: Verdict) -> Verdict:
    rank = {
        VerdictLevel.GOOD: 0,
        VerdictLevel.WARNING: 1,
        VerdictLevel.CRITICAL: 2,
        VerdictLevel.SKIPPED: -1,
    }
    return first if rank[first.level] >= rank[second.level] else second
