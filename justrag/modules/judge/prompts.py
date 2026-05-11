from __future__ import annotations

FAITHFULNESS_PROMPT = """\
Evaluate grounding of each factual claim in the answer against provided chunks.
Return JSON only: {"claims":[{"claim":"...","grounded":true,"source_chunk_id":"..."}]}
"""

CORRECTNESS_PROMPT = """\
Rate answer correctness versus ground truth on a 1..5 integer scale.
Return JSON only: {"score":4,"rationale":"..."}
"""

UTILIZATION_PROMPT = """\
Return referenced retrieved chunk ids used by the answer.
Return JSON only: {"referenced_chunk_ids":["chunk-1"]}
"""
