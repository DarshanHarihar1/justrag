# 06 — Module 4: Retrieval Scorer LLD

> Detailed design for `justrag/modules/retrieval/`. Scores the user's actual end-to-end retriever, builds the unified per-query latency budget, identifies failing queries, and compares dense / sparse / hybrid modes.

---

## 1. Goals

1. Score the user's **real** retriever (their vector DB, their embedding model, their config) against the configured queries + ground truth.
2. Compute the **unified per-query latency budget** (`embed_query`, `vector_search`, `rerank`, `fetch+assemble`) — the same data the HTML report renders as a stacked bar chart.
3. Identify **failing queries** (Recall@10 = 0) and cluster their failure mode (numeric, temporal, OOV, paraphrase, etc.).
4. Compare retrieval **modes** (`dense` / `sparse` / `hybrid`) and emit a `Recommendation` if a different mode would help.
5. Produce per-query traces consumed by the HTML Visual Query Debugger (Reporters LLD §6).

---

## 2. Module Layout

```
modules/retrieval/
├── __init__.py
├── module.py             # RetrievalScorer
├── modes/
│   ├── __init__.py
│   ├── dense.py          # vector-DB query
│   ├── sparse.py         # in-memory BM25 (rank_bm25)
│   └── hybrid.py         # Reciprocal Rank Fusion (RRF)
├── budget.py             # unified latency stopwatch + LatencyBreakdown
├── failures.py           # zero-hit clustering + diagnosis
├── trace.py              # per-query trace for Visual Debugger
└── report.py             # artefacts builder
```

---

## 3. Data Models

```python
class RetrievalMode(str, Enum):
    DENSE = "dense"
    SPARSE = "sparse"
    HYBRID = "hybrid"

class RetrievedChunk(BaseModel):
    chunk_id: str
    score: float                           # cosine for dense; BM25 / fused for others
    rank: int
    text: str                              # included for trace
    source: str                            # doc.source_path
    page: int | None = None

class QueryTrace(BaseModel):
    """Single-query record consumed by Visual Query Debugger."""
    query_id: str
    query_text: str
    mode: RetrievalMode
    retrieved: list[RetrievedChunk]        # top-k
    relevant_chunk_ids: list[str]          # from GT
    relevant_chunk_text: dict[str, str]    # for "✅ Correct chunk (not retrieved)"
    metrics: dict[str, float]              # {"ndcg_at_5": 0.0, "recall_at_10": 0.0, "rr": 0.0}
    latency: dict[str, float]              # ms per step
    diagnosis: str | None = None           # populated by failures.diagnose

class FailureCluster(BaseModel):
    pattern: str                           # "numeric", "temporal", "oov", "paraphrase", "other"
    n_queries: int
    sample_query_ids: list[str]
    suggested_action: str                  # remediation message

class RetrievalArtefacts(BaseModel):
    primary_mode: RetrievalMode
    per_mode_metrics: dict[RetrievalMode, MetricBundle]
    latency_breakdown: LatencyBreakdown
    n_zero_recall: int
    failure_clusters: list[FailureCluster]
    traces: list[QueryTrace]               # ALL queries; large — separate artefact file
    best_mode: RetrievalMode
```

---

## 4. Mode Implementations

### 4.1 Dense (`modes/dense.py`)

```python
class DenseRetriever:
    def __init__(self, embedder: EmbedderConnector, vectordb: VectorDBConnector): ...
    async def search(self, query: Query, top_k: int) -> list[RetrievedChunk]:
        with budget.step("embed_query"):
            qv = await self.embedder.embed_query(query.text)
        with budget.step("vector_search"):
            hits = await self.vectordb.query(qv, top_k=top_k)
        with budget.step("fetch_assemble"):
            return [self._to_chunk(h, rank=i) for i, h in enumerate(hits)]
```

### 4.2 Sparse (`modes/sparse.py`)

```python
class SparseRetriever:
    """
    rank_bm25 over locally-loaded corpus (using the same chunking as dense).
    The BM25 index is built once, cached in-memory, keyed by
    (corpus_hash, chunking_params).
    Tokenizer is configurable per language (cfg.retrieval.bm25_tokenizer).
    """
    async def search(self, query: Query, top_k: int) -> list[RetrievedChunk]: ...
```

### 4.3 Hybrid (`modes/hybrid.py`)

```python
def reciprocal_rank_fusion(
    dense: list[RetrievedChunk],
    sparse: list[RetrievedChunk],
    *, k: int = 60, weight_dense: float = 0.5,
) -> list[RetrievedChunk]:
    """
    score(c) = weight_dense  * 1/(k + rank_dense(c))
             + (1-weight_dense) * 1/(k + rank_sparse(c))
    Sort desc, dedupe by chunk_id (keep highest), return top_k.
    """

class HybridRetriever:
    def __init__(self, dense, sparse, fusion_weight: float): ...
    async def search(self, query, top_k) -> list[RetrievedChunk]:
        # run dense + sparse in parallel via asyncio.gather
        # then fuse
```

---

## 5. Latency Budget (`budget.py`)

```python
class LatencyStopwatch:
    """Async-aware stopwatch with named steps."""
    def __init__(self): self._steps: dict[str, list[float]] = defaultdict(list)

    @contextmanager
    def step(self, name: str):
        t0 = time.perf_counter_ns()
        try: yield
        finally:
            self._steps[name].append((time.perf_counter_ns() - t0) / 1e6)

    def to_breakdown(self, n_queries: int) -> LatencyBreakdown:
        # numpy.percentile per step; total = sum(per-step means)
```

A single `LatencyStopwatch` instance is shared across:
- Module 4 (this file) — `embed_query`, `vector_search`, `fetch_assemble`
- Module 5 — `rerank` step
- Optional `generate` step from Module 6 (when generation is enabled)

The unified breakdown is owned by Module 4 (it sees every step) and surfaced in the HTML report.

### 5.1 Step Names (canonical)

```
embed_query, vector_search, sparse_search, fuse, rerank, fetch_assemble, generate
```

Reporters render only the steps with non-empty samples; absent steps don't appear in the bar chart.

---

## 6. Failure Analysis (`failures.py`)

```python
PATTERN_HEURISTICS: dict[str, Callable[[Query], bool]] = {
    "numeric":   lambda q: bool(re.search(r"\b\d{2,}\b", q.text)),
    "temporal":  lambda q: bool(re.search(r"\b(Q[1-4]|FY?\s?\d{2,4}|20\d{2}|January|...)\b", q.text, re.I)),
    "oov":       lambda q: any(_is_named_entity(t) for t in tokenize(q.text)),  # spaCy NER
    "paraphrase":lambda q: q.metadata.get("source") == "synth" and len(q.text.split()) > 12,
}

def diagnose_zero_recall(
    failing_queries: list[Query],
) -> list[FailureCluster]:
    """
    For each pattern in PATTERN_HEURISTICS, count matches.
    Cluster := pattern with > 30% of failing queries OR ≥ 5 queries.
    Pre-canned suggested_action per pattern.
    """

SUGGESTED_ACTIONS = {
    "numeric":   "Enable hybrid BM25 — exact term match for numbers.",
    "temporal":  "Enable hybrid BM25 + add date-aware tokenization.",
    "oov":       "Try a domain-tuned embedding model (BGE-large or E5-instruct).",
    "paraphrase":"Increase top_k or apply a cross-encoder reranker (Module 5).",
    "other":     "Inspect failing queries individually in the HTML Visual Debugger.",
}
```

Diagnosis is best-effort — if no cluster passes the 30%/5-query bar, the report falls back to "Inspect failing queries individually" with a link to the Visual Debugger filter.

---

## 7. Per-Query Trace (`trace.py`)

Each scored query produces a `QueryTrace` with:

- The retrieved chunks (full text included, capped at 500 chars per chunk).
- The expected ground-truth chunks (text included for the HTML "✅ Correct chunk" panel).
- Per-step latency.
- Computed per-query metrics.
- Diagnosis (populated for zero-recall queries).

Traces are persisted to `artefacts/traces.jsonl` (one line per query) — kept out of the main `ModuleResult.artefacts` to keep that JSON small.

---

## 8. Module Algorithm

```
RetrievalScorer.run(ctx) → ModuleResult
────────────────────────────────────────
0. supports():
     return True   # always runs

1. Build retrievers for evaluation:
     primary_mode = cfg.retrieval.mode
     all_modes    = [DENSE, SPARSE, HYBRID]
     # Sparse/hybrid require a local BM25 index — build once.
     bm25 = SparseRetriever.build(ctx.corpus, ctx.chunking_best or default)

2. For each mode in all_modes:
     - Run every query, collect QueryTrace.
     - Aggregate MetricBundle.
     - Sum per-mode latency contributions to a SHARED stopwatch
       only for primary_mode (the one the user is actually running).

3. Determine best_mode = argmax `ndcg_at_5` across modes.

4. Failure analysis on primary_mode:
     failing = [q for q in traces if recall_at_10(q) == 0]
     clusters = diagnose_zero_recall(failing)

5. Build LatencyBreakdown from primary_mode stopwatch.

6. Verdict:
     v_quality = verdict_for("ndcg_at_5", primary.metrics.ndcg_at_k[5], thresholds)
     # Latency is informational only here — Module 3 owns the latency verdict.
     final = v_quality

7. Recommendations:
     # Mode change
     If best_mode != primary_mode AND best.ndcg5 - primary.ndcg5 > 0.03:
         emit Recommendation(
             config_patch={"/retrieval/mode": best_mode},
             expected_delta={"ndcg_at_5": best.ndcg5 - primary.ndcg5},
             rationale=f"{best_mode} fixes {n_helped} zero-recall queries",
             requires_full_rerun=False,
         )
     # Top-k bump
     If many zero-recall queries hit top_k boundary (relevant chunk found at rank > top_k):
         emit Recommendation for top_k increase.

8. Persist traces.jsonl, return ModuleResult with artefacts.
```

### 8.1 Retrieval Mode Comparison Optimisation

To avoid running queries 3× (dense, sparse, hybrid), we share work:

- Compute dense retrieval **once** per query.
- Compute sparse retrieval **once** per query.
- Hybrid is RRF over already-computed dense + sparse → no additional retrieval calls.

So total retrieval cost ≈ 2× single-mode (one dense + one sparse), not 3×.

---

## 9. Cross-Module Data Flow

| Consumer | What it consumes |
|---|---|
| **Module 5 — Reranker** | `traces` (top-k candidate chunks per query) — passed in-memory through the orchestrator's `ScanContext.scratch` to avoid re-retrieval. |
| **Module 6 — Judge** | `traces` (final retrieved chunks) for context-utilization measurement. |
| **Auto-Fix Engine** | `Recommendation` + `metrics` for before/after diff. |
| **HTML Report** | `traces.jsonl` for Visual Query Debugger; `LatencyBreakdown` for stacked bar chart; `failure_clusters` for failure callout. |

---

## 10. Sample Output Mapping

| HLD line | Field path |
|---|---|
| `embed_query 80ms 26%` | `latency_breakdown.steps[name="embed_query"].avg_ms` and `step_share` |
| `Reranker accounts for 59% of query latency` | computed from `step_share["rerank"]` |
| `12 queries with Recall@10 = 0; pattern: numeric/date references` | `n_zero_recall` + first cluster in `failure_clusters` |
| `Recommendation: Enable hybrid BM25` | `failure_clusters[0].suggested_action` |

---

## 11. Configuration Block

```yaml
modules:
  retrieval:
    compare_modes: [dense, sparse, hybrid]    # use [] to skip mode comparison
    n_eval_queries: 200                       # cap queries actually scored
    bm25_tokenizer: english
    rrf_k: 60
    fusion_weight_dense: 0.5
    persist_traces: true                      # disable for sensitive corpora
```

---

## 12. Cost Model

- One **embedding call per query** (cached after first run).
- One **vector DB call per query** (sparse path adds zero cost — runs locally).
- `estimate_cost_usd` returns `n_queries * embed_query_token_estimate * provider_rate`. BM25 is free.

---

## 13. Error Handling

| Failure | Behaviour |
|---|---|
| Embedder fails on a query | Skip that query (log WARNING), continue; metrics computed on remaining |
| Vector DB returns empty for all queries | CRITICAL verdict, "Check corpus is ingested" |
| BM25 build fails (e.g., empty corpus) | Disable sparse/hybrid modes, emit WARNING, continue with dense |
| Trace file write fails | WARNING, traces not persisted; module result still emitted |

---

## 14. Testing Strategy

| Layer | Tests |
|---|---|
| `modes.dense` | Mock embedder + mock vector DB → assert correct top-k passed through |
| `modes.sparse` | Hand-built corpus + queries → expected BM25 ordering |
| `modes.hybrid.reciprocal_rank_fusion` | Property test: result respects RRF formula; deterministic |
| `failures.diagnose_zero_recall` | Synthetic query sets per pattern → expected clusters |
| `budget.LatencyStopwatch` | Concurrent stopwatch usage from multiple coroutines doesn't lose samples |
| Integration | Fixture corpus + 50 queries; assert recommendation emitted when sparse ≫ dense |
| Trace JSON schema | Snapshot `traces.jsonl` line for stable schema |

---

## 15. Open Questions

1. **Custom retrievers.** Some users have a custom retrieval service in front of their vector DB. Adding a `retrieval.custom_endpoint` URL with a JSON contract would let justrag score those too. v1.1.
2. **Graded NDCG.** When ground truth has graded relevance, we should pass grades through; current code uses binary. Tracked in Core LLD Open Questions.
3. **Reranker step ownership.** The `rerank` step appears in `LatencyBreakdown` but is timed by Module 5. Currently Module 4 only adds it via the shared stopwatch when Module 5 has run. If user runs `--module retrieval` alone, the rerank step is absent (acceptable).
