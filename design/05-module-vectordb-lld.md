# 05 — Module 3: Vector DB Profiler LLD

> Detailed design for `justrag/modules/vectordb/`. Profiles the user's *running* vector DB across warm latency, ANN-vs-exact accuracy, and (for self-hosted) HNSW `ef_search` sweep.

---

## 1. Goals

1. Measure realistic warm-cache latency (after a 20-query warmup) at p50/p95/p99.
2. Focus on warm-cache latency in v1; OS-level cold-cache orchestration is deferred to v1.1.
3. Compute **ANN Recall** vs an exact (brute-force) ground truth on the same corpus subset.
4. For self-hosted DBs, sweep `ef_search ∈ {32, 64, 128, 256}` and recommend the optimal point on the recall/latency Pareto front.
5. Skip cleanly on managed DBs that don't expose tuning knobs (Pinecone, Weaviate Cloud).
6. Emit a `Recommendation` for `vectordb.extra.ef_search` (or per-provider equivalent) when applicable.

---

## 2. Module Layout

```
modules/vectordb/
├── __init__.py
├── module.py             # VectorDBProfiler
├── latency.py            # warm/cold timing + percentiles
├── ann.py                # ANN-vs-exact recall
├── ef_sweep.py           # HNSW ef_search sweep (gated)
└── report.py             # artefacts builder
```

---

## 3. Data Models

```python
class LatencyMeasurement(BaseModel):
    p50_ms: float
    p95_ms: float
    p99_ms: float
    mean_ms: float
    n_queries: int

class WarmColdProfile(BaseModel):
    warm: LatencyMeasurement
    cold: LatencyMeasurement | None = None         # reserved for v1.1
    cold_unavailable_reason: str | None = "v1_no_os_cache_probe"

class AnnAccuracy(BaseModel):
    n_queries: int
    top_k: int
    ann_recall: float                              # |ANN ∩ Exact| / k, mean across queries
    per_query_recall: list[float]
    exact_top_k_source: Literal["brute_force_faiss"]

class EfSweepRow(BaseModel):
    ef_search: int
    ann_recall: float
    p95_ms: float
    p50_ms: float

class VectorDBArtefacts(BaseModel):
    profile: WarmColdProfile
    ann: AnnAccuracy
    ef_sweep: list[EfSweepRow]                     # empty if not supported
    recommended_ef: int | None
    db_provider: str
    collection_name: str
    is_self_hosted: bool
```

---

## 4. Connector Capability Probe

Vector DB connectors expose:

```python
class VectorDBConnector(Protocol):
    name: str
    is_self_hosted: bool

    async def query(self, vector: list[float], top_k: int) -> list[QueryHit]: ...

    def supports_ef_sweep(self) -> bool: ...
    async def set_ef_search(self, ef: int) -> None: ...   # raises NotImplementedError if not supported

    async def get_index_stats(self) -> IndexStats: ...    # n_vectors, dim, index_type, ef_construction
```

| Provider | `is_self_hosted` | `supports_ef_sweep` |
|---|---|---|
| Qdrant (local URL) | True | True |
| Milvus | True | True |
| Chroma | True | True |
| Qdrant Cloud | False | False |
| Pinecone | False | False |
| Weaviate Cloud | False | False |

The "self-hosted" bit is determined by URL inspection (`localhost`, private IP, explicit `is_self_hosted: true` override in YAML).

---

## 5. Module Algorithm

```
VectorDBProfiler.run(ctx) → ModuleResult
─────────────────────────────────────────
0. supports():
     return cfg.vectordb.provider in registry  # always True if registered

1. Sanity:
     stats = connector.get_index_stats()
     if stats.n_vectors == 0:
         return ModuleResult(verdict=Verdict(CRITICAL, "Empty collection"))

2. Build query workload:
     queries = ctx.queries (capped at 200 by default)
     Embed each query (cached via Module 2's primary embedder).
     (We DO NOT re-ingest the corpus; we profile the user's already-loaded DB.)

3. Warm-cache profile (latency.py):
     a. Run 20-query warmup, discard timings.
     b. Time N = min(200, len(queries)) queries serially → record latency per call.
     c. compute p50/p95/p99/mean.

4. ANN-vs-exact (ann.py):
     a. Sample S = min(500, n_queries) queries.
     b. Build a brute-force FAISS IndexFlatIP from the **vectors as currently stored
        in the DB**. We retrieve them via connector.fetch_vectors_paginated() if
        supported; else we re-embed our local corpus sample (logged as a warning).
     c. For each sampled query:
          ann_top_k     = connector.query(q_emb, top_k=cfg.retrieval.top_k)
          exact_top_k   = faiss.search(q_emb, top_k)
          recall_q      = |ann_ids ∩ exact_ids| / top_k
     d. ann_recall = mean(recall_q).

5. ef_sweep (ef_sweep.py):
     If connector.supports_ef_sweep():
         For ef in [32, 64, 128, 256]:
             connector.set_ef_search(ef)
             warm-cache run → p50/p95
             ANN recall on same sample
             append EfSweepRow.
         Restore original ef.
         Recommended ef = first row whose recall ≥ 0.95, else last (highest) row.
     Else:
         ef_sweep = []; recommended_ef = None

6. Verdict:
     v_lat   = verdict_for("p95_warm_ms", profile.warm.p95_ms, thresholds)
     v_recall = verdict_for("ann_recall", ann.ann_recall, thresholds)
     final = max(v_lat.level, v_recall.level)

7. Recommendation:
     If recommended_ef AND recommended_ef != current_ef:
         Recommendation(
           module="vectordb",
           summary=f"Increase ef_search {current_ef} → {recommended_ef}",
           rationale=f"ANN recall {ann.ann_recall:.2f} → ≥ 0.95",
           config_patch={f"/vectordb/extra/ef_search": recommended_ef},
           expected_delta={"ann_recall": +diff},
           confidence=0.9,
           requires_full_rerun=False,
         )

8. Persist artefacts; return ModuleResult.
```

---

## 6. Latency Methodology (`latency.py`)

```python
async def measure_latency(
    fn: Callable[[int], Awaitable[Any]],
    queries: list[np.ndarray], *, warmup: int = 20,
) -> LatencyMeasurement:
    """
    1. Warmup: call fn(query[i % warmup]) for i in 0..warmup-1; ignore results.
    2. Sequential timing (single-thread to capture true serial latency):
         t0 = perf_counter_ns()
         await fn(q)
         record (t1 - t0) / 1_000_000 ms
    3. Compute p50/p95/p99 via numpy.percentile (no aggregation library).
    """
```

We deliberately use **sequential** timing — the goal is per-query user-perceived latency, not throughput. Concurrent measurement is exposed as a separate `--concurrent N` mode in `bench vectordb` (out of scope for default scan).

---

## 7. Cold Cache Status (v1)

Cold-cache measurement is intentionally not performed in v1 because it requires OS-level manipulation and elevated privileges on some platforms.

`artefacts.profile.cold` remains `None` and `cold_unavailable_reason` is set to `v1_no_os_cache_probe`.

---

## 8. ef_search Sweep (`ef_sweep.py`)

```python
EF_SEARCH_GRID = [32, 64, 128, 256]

async def sweep(
    connector: VectorDBConnector, queries: list[np.ndarray],
    exact_neighbors: dict[int, set[str]],
) -> list[EfSweepRow]:
    """
    Iterate EF_SEARCH_GRID; for each:
      - connector.set_ef_search(ef)
      - run warmup + timing
      - run ANN recall against exact_neighbors
    Restores connector to original ef before returning, even on exception.
    """

def pick_recommended(rows: list[EfSweepRow], target_recall: float = 0.95) -> int:
    candidates = [r for r in rows if r.ann_recall >= target_recall]
    if not candidates:
        return rows[-1].ef_search          # fall back to highest tested
    return min(candidates, key=lambda r: r.p95_ms).ef_search
```

The sweep mutates DB state. Failure mid-sweep must restore the original `ef_search`. This is enforced via `try/finally` plus a startup snapshot: `original_ef = await connector.get_ef_search()`.

---

## 9. Sample Output Mapping

| HLD line | Field path |
|---|---|
| `Warm cache p50: 18ms p95: 34ms p99: 61ms ✓ Good` | `artefacts.profile.warm.*` |
| `ANN Recall ≥ 0.95 → recommend ef_search=128` | `artefacts.recommended_ef` |
| `Cold cache measurement unavailable in v1` | `artefacts.profile.cold_unavailable_reason` |

---

## 10. Configuration Block

```yaml
modules:
  vectordb:
    n_latency_queries: 200
    n_ann_queries: 500
    ef_sweep:
      enabled: true
      grid: [32, 64, 128, 256]
      target_recall: 0.95
```

---

## 11. Cost & Side Effects

- This module makes **vector DB query calls** but no embedding/LLM API calls beyond what's already cached (queries embedded by Module 2).
- It mutates `ef_search` only during the sweep, with `try/finally` restoration. The user's collection contents are **never** modified.
- `bench vectordb --no-mutate` flag disables `set_ef_search` entirely (read-only mode for production DBs).

---

## 12. Error Handling

| Failure | Behaviour |
|---|---|
| Connector auth/network | `ConnectorError` → CRITICAL verdict, no recommendation |
| Empty collection | CRITICAL verdict with "Ingest the corpus first" remediation |
| `set_ef_search` fails mid-sweep | Restore original; abort sweep with WARNING; keep warm/cold + ann results |
| `fetch_vectors_paginated` unsupported | Fall back to re-embedding local corpus for ANN comparison; emit WARNING |
| Cold-cache requested | Not supported in v1; module continues with warm metrics only |

---

## 13. Testing Strategy

| Layer | Tests |
|---|---|
| `latency.measure_latency` | Synthetic stub with known sleep distribution; assert percentile correctness |
| `ann.compute` | Known top-k overlap matrices → expected recall |
| `ef_sweep.pick_recommended` | Edge cases: all below threshold, all above, exact-tie |
| Connector capability matrix | Each connector reports correct `is_self_hosted` / `supports_ef_sweep` |
| Integration (Qdrant docker fixture) | Spin up local Qdrant via `pytest-docker`, ingest 1k vectors, run full module |
| Mock managed DB | Pinecone connector with `supports_ef_sweep=False` → assert sweep skipped, message rendered |

---

## 14. Open Questions

1. **Cold-cache methodology.** Add optional OS/provider-specific cold-start probes in v1.1 behind explicit opt-in flags.
2. **Index health diagnostics** (e.g., HNSW graph statistics, fragment ratio) are provider-specific. Worth surfacing as a separate `index_health` artefact section.
3. **Multiple collections.** Some users run multiple collections per scan. v1 profiles only `cfg.vectordb.collection`; multi-collection support deferred.
