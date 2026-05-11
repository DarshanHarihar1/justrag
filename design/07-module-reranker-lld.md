# 07 — Module 5: Reranker Impact Analyzer LLD

> Detailed design for `justrag/modules/reranker/`. Quantifies the quality gain and latency cost of reranking and recommends the best reranker for the user's latency SLA.

---

## 1. Goals

1. Compare reranker candidates (Cohere v3, BGE cross-encoder, none/baseline) on the same retrieved candidate sets.
2. Report per-metric **delta vs baseline** (Recall@k, Precision@k, MRR, NDCG@k).
3. Measure **end-to-end latency overhead** (avg + p95) added by each reranker, integrated with Module 4's latency budget.
4. Issue a clear **verdict + recommendation**: which reranker (if any) gives the best quality-per-millisecond at the configured latency SLA.
5. Skip ColBERT (per HLD note — requires PLAID index, not a drop-in reranker).

---

## 2. Module Layout

```
modules/reranker/
├── __init__.py
├── module.py             # RerankerImpactAnalyzer
├── candidates.py         # default candidate roster + resolution
├── score.py              # rerank execution per candidate
├── compare.py            # baseline vs reranker delta + Pareto pick
└── report.py             # artefacts builder
```

---

## 3. Data Models

```python
class RerankerKey(BaseModel, frozen=True):
    provider: Literal["cohere", "bge", "none"]
    model: str | None = None             # None for baseline

    @property
    def slug(self) -> str:
        return "baseline" if self.provider == "none" else f"{self.provider}/{self.model}"
    @property
    def is_local(self) -> bool: return self.provider == "bge"

class RerankerRunResult(BaseModel):
    reranker: RerankerKey
    metrics: MetricBundle                 # over reranked top_n
    latency_avg_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
    cost_usd: float
    cost_per_1k_pairs: float
    n_pairs_scored: int

class RerankerArtefacts(BaseModel):
    baseline: RerankerRunResult
    candidates: list[RerankerRunResult]   # excludes baseline
    deltas: dict[str, dict[str, float]]   # slug → {ndcg_at_5: +0.10, mrr: +0.17, ...}
    best_quality: RerankerRunResult       # highest ndcg_at_5
    best_value: RerankerRunResult         # quality-per-ms Pareto pick
    sla_recommended: RerankerRunResult | None
    latency_budget_p95_ms_target: float | None  # from cfg if set
```

---

## 4. Default Candidate Roster

```python
DEFAULT_CANDIDATES: list[RerankerKey] = [
    RerankerKey(provider="cohere", model="rerank-english-v3.0"),
    RerankerKey(provider="bge",    model="bge-reranker-large"),
    RerankerKey(provider="bge",    model="bge-reranker-base"),
]
BASELINE = RerankerKey(provider="none")

# Multilingual variants substituted automatically when ctx.detected_language != "en":
MULTILINGUAL_VARIANTS = {
    ("cohere", "rerank-english-v3.0"): ("cohere", "rerank-multilingual-v3.0"),
    ("bge",    "bge-reranker-large"):  ("bge",    "bge-reranker-v2-m3"),
}
```

CLI flag `--compare cohere,bge` selects a subset; user-supplied YAML overrides take precedence.

---

## 5. Module Algorithm

```
RerankerImpactAnalyzer.run(ctx) → ModuleResult
───────────────────────────────────────────────
0. supports():
     return True   # baseline always runnable; per-candidate skip if missing key

1. Acquire candidate retrieval set:
     traces = ctx.scratch.get("retrieval_traces")  # populated by Module 4
     if traces is None:
         # User ran `bench reranker` standalone — perform a quick retrieval pass
         traces = await _quick_retrieve(ctx, top_n=DEFAULT_RETRIEVAL_TOP_N)
     # Each trace already holds top-N candidate chunks per query.

2. Compute baseline metrics from traces (no reranker):
     baseline = score_baseline(traces, k_values=cfg.evaluation.k_values)

3. For each candidate in candidates (parallel up to cfg.runtime.embedding_concurrency):
     # cost guard
     est_cost = candidate.estimate_cost(n_queries × n_pairs_per_query)
     if budget exceeded: skip with WARNING

     # actual run
     for each trace:
         pairs = [(query.text, c.text) for c in trace.retrieved[:top_n]]
         with stopwatch.step("rerank"):
             scores = await connector.rerank(query.text, pairs)
         reordered = sort by score desc → take top cfg.reranker.top_n
         compute metrics for this query.
     aggregate → MetricBundle, latency stats, cost.

4. Compute deltas:
     deltas[slug] = {
       "ndcg_at_k":   reranker.ndcg_at_k - baseline.ndcg_at_k,
       "precision_at_k": ...,
       "mrr":      reranker.mrr - baseline.mrr,
     }
     # Recall@top_n is unchanged by definition (reranker re-orders; cannot add docs).

5. Pareto picks:
     best_quality = argmax ndcg_at_5 across candidates
     best_value   = argmax (ndcg_at_5 / latency_avg_ms) across candidates

6. SLA-aware pick:
     sla_target = cfg.modules.reranker.sla_p95_ms (else None)
     if sla_target:
         eligible = [c for c in candidates if c.latency_p95_ms ≤ sla_target]
        sla_recommended = max(eligible, key=ndcg_at_5) if eligible else None

7. Verdict:
     v_quality = verdict_for("mrr", best_quality.metrics.mrr, thresholds)
     # Latency is informational — Module 3/4 own latency verdicts.
     final = v_quality

8. Recommendation:
     If sla_recommended AND sla_recommended.slug != current.slug:
         emit Recommendation with config_patch for /reranker
     Elif best_value differs and delta > 0.03 NDCG:
         emit Recommendation for best_value
     Else: no recommendation, just deltas.

9. Persist artefacts; return ModuleResult.
```

### 5.1 Reranker Execution Detail (`score.py`)

```python
async def rerank_one(
    connector: RerankerConnector,
    query: str,
    candidates: list[RetrievedChunk],
    top_n: int,
) -> list[RetrievedChunk]:
    """
    1. Build (query, candidate.text) pairs.
    2. connector.rerank(query, [c.text for c in candidates])  → list[float] scores.
    3. Sort candidates by score desc; assign new rank; return top_n.
    """
```

The reranker connector contract is detailed in [10 — Connectors §5](./10-connectors-lld.md#5-reranker-connectors).

---

## 6. Latency Integration

The `rerank` step name is reserved in the unified `LatencyStopwatch` (Module 4 §5.1). When this module runs:

- It adds samples to `stopwatch.step("rerank")` per query for the **primary** candidate (the one matching `cfg.reranker`).
- Per-candidate latency tables are kept in `RerankerRunResult.latency_*_ms` and rendered in the comparison table.

---

## 7. Sample Output Mapping

| HLD line | Field path |
|---|---|
| `Recall@10: 0.82 → 0.82 (unchanged — reranker cannot add new docs)` | computed from `baseline.metrics.recall_at_k[10]` & primary candidate |
| `Precision@3: 0.54 → 0.71 (+31% ✓)` | `deltas[primary_slug]["precision_at_3"]` |
| `MRR: 0.61 → 0.78 (+28% ✓)` | `deltas[primary_slug]["mrr"]` |
| `Cohere Rerank v3: +180ms avg, +260ms p95` | `candidates[i].latency_avg_ms / latency_p95_ms` |
| `BGE delivers equivalent quality at 4.5x less latency` | derived in `compare.compose_summary(candidates)` |

---

## 8. Configuration Block

```yaml
reranker:
  provider: cohere
  model: rerank-english-v3.0
  top_n: 5

modules:
  reranker:
    candidates:
      - {provider: cohere, model: rerank-english-v3.0}
      - {provider: bge,    model: bge-reranker-large}
    sla_p95_ms: 300                # if set, drives sla_recommended
    candidate_set_top_n: 50        # how many to feed into reranker
```

---

## 9. Cost Model

```python
def estimate_cost_usd(self, ctx) -> float:
    n_queries = min(len(ctx.queries), ctx.cfg.modules.reranker.n_eval_queries or 200)
    n_pairs   = n_queries * cfg.modules.reranker.candidate_set_top_n
    total = 0.0
    for cand in candidates_excluding_local:
        rate = registry.rate(cand)        # e.g., $2 / 1k pairs for Cohere v3
        total += n_pairs * rate / 1000
    return total
```

Local rerankers (BGE) report $0; their CPU/GPU cost is reflected in latency, not USD.

---

## 10. Error Handling

| Failure | Behaviour |
|---|---|
| Cohere auth/quota | Skip that candidate, mark Verdict(SKIPPED), continue |
| BGE local model load fails (download, GPU OOM) | Skip with WARNING; suggest CPU fallback |
| Empty candidate set for a query (no retrieval hits) | Trivially scored; doesn't crash; metrics simply contribute 0 |
| All candidates fail | `ModuleError("reranker.all_candidates_failed")` → CRITICAL |
| `--module reranker` standalone with no retrieval traces | Run quick dense retrieval over `n_eval_queries` to populate, log INFO |

---

## 11. Testing Strategy

| Layer | Tests |
|---|---|
| `score.rerank_one` | Mock connector returning known scores → expected reorder + top_n |
| `compare.compute_deltas` | Synthetic baseline + reranker → expected delta dict |
| `compare.pareto_value` | 3 candidates with hand-set (quality, latency) → expected Pareto pick |
| Multilingual auto-substitute | Set `ctx.detected_language="de"` + English candidate → multilingual variant chosen |
| End-to-end (mocked) | 5 queries × 10 candidates × 2 rerankers → assert `MetricBundle`, deltas, sla_recommended |
| SLA gating | latency_p95 above SLA → not selected even if NDCG higher |

---

## 12. Open Questions

1. **ColBERT** (PLAID-based) — explicitly excluded per HLD §Module 5 note. If we add it later, it belongs in **Module 4** as a separate retrieval mode, not here.
2. **Per-query reranker selection.** Some queries (e.g., short factoid) don't need reranking. A future "smart-skip" policy could save 30%+ latency at marginal quality cost.
3. **Distillation candidates.** Smaller, faster reranker variants (e.g., `bge-reranker-v2-gemma`) — should we surface these in the default roster? Defer to user opt-in via YAML.
