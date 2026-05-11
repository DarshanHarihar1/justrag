# 03 — Module 1: Chunking Analyzer LLD

> Detailed design for `justrag/modules/chunking/`. Performs a 2D parameter sweep over (chunk_size × overlap_pct × strategy) and identifies dead-zone chunks that retrieval never reaches.

---

## 1. Goals

1. Enumerate (strategy, chunk_size, overlap%) combinations and rank them by `ndcg_at_5` / `recall_at_10` on the user's queries + ground truth.
2. Detect **dead-zone** chunks — those never retrieved across the query set — and report the ratio.
3. Emit a single `Recommendation` for the best (chunk_size, overlap, strategy) tuple to the Fix Engine.
4. Be cost-free wrt the user's vector DB: all sweep iterations build an **in-memory FAISS index** with the configured embedding model.
5. Stay tractable: cap default sweep at 11 combinations in v1; semantic strategy and full-grid exhaustive search move to v1.1.

---

## 2. Module Layout

```
modules/chunking/
├── __init__.py
├── module.py             # ChunkingAnalyzer (implements Module protocol)
├── strategies/
│   ├── __init__.py
│   ├── base.py           # ChunkingStrategy protocol
│   ├── fixed.py          # FixedSizeStrategy
│   ├── recursive.py      # RecursiveStrategy (LangChain-style)
│   ├── sentence.py       # SentenceStrategy (spaCy/NLTK)
│   └── semantic.py       # SemanticStrategy (embedding-based, v1.1)
├── sweep.py              # parameter grid + parallel execution
├── deadzone.py           # dead-zone detector
├── duplicates.py         # semantic duplicate detector (cosine > 0.95)
└── report.py             # build ModuleResult.artefacts
```

---

## 3. Default Parameter Grid

```python
DEFAULT_GRID = ChunkingGrid(
    strategies=["fixed", "recursive", "sentence"],
    chunk_sizes=[256, 512, 1024],
    overlap_pcts=[0.0, 0.10, 0.20],
)
# total = 3 × 3 × 3 = 27 combinations
```

To stay under the v1 budget, the **default policy** is:

1. Run `recursive × {256, 512, 1024} × {0.0, 0.10, 0.20}` (9 combos) as the warm pass.
2. Pick the best (size, overlap), then sweep remaining v1 strategies at that point (2 more combos).
3. Total: **11 combos** by default.

`--full-sweep` and semantic strategy sweeps are deferred to v1.1.

```python
class ChunkingGrid(BaseModel):
    strategies: list[Literal["fixed", "recursive", "sentence"]]
    chunk_sizes: list[int]
    overlap_pcts: list[float]   # 0..0.5
    full_sweep: bool = False
```

---

## 4. Data Models

```python
class ChunkingParams(BaseModel):
    strategy: str
    chunk_size: int
    overlap_pct: float

    @property
    def overlap_tokens(self) -> int:
        return int(self.chunk_size * self.overlap_pct)

class Chunk(BaseModel):
    id: str                              # sha1(text)[:16]
    doc_id: str
    text: str
    char_start: int
    char_end: int
    token_count: int
    page: int | None = None
    metadata: dict[str, Any] = {}

class ChunkingRunResult(BaseModel):
    params: ChunkingParams
    n_chunks: int
    avg_chunk_tokens: float
    metrics: MetricBundle                # from core.metrics.aggregate
    dead_zone_ratio: float
    dead_zone_count: int
    duplicate_pairs: int
    duration_ms: int
    embed_cost_usd: float

class ChunkingArtefacts(BaseModel):
    grid_results: list[ChunkingRunResult]
    best: ChunkingRunResult
    overlap_impact: dict[float, float]    # overlap_pct → ndcg_at_5 at best size/strategy
    size_impact: dict[int, float]         # size → ndcg_at_5 at best overlap_pct/strategy
    dead_zone_chunks: list[str]           # chunk IDs from best run, exportable
    duplicate_pairs: list[tuple[str, str, float]]  # (id_a, id_b, cosine)
```

---

## 5. Strategy Protocol

```python
class ChunkingStrategy(Protocol):
    name: str
    def split(
        self, doc: Document, params: ChunkingParams, *, tokenizer: Tokenizer
    ) -> list[Chunk]: ...

# Implementations:
class FixedSizeStrategy:
    """
    Pure token-window splitter. Walks the document in steps of
    (chunk_size - overlap_tokens). Last window is padded if shorter.
    """

class RecursiveStrategy:
    """
    LangChain-style: splits on hierarchical separators
    ["\n\n", "\n", ". ", " ", ""]. Each separator level merges
    neighbouring pieces until target chunk_size is reached.
    """

class SentenceStrategy:
    """
    spaCy `senter` segments doc into sentences, then groups consecutive
    sentences until ≥ chunk_size tokens, with `overlap_tokens` of trailing
    sentences carried into next chunk.
    """

class SemanticStrategy:
    """
    Embeds each sentence; merges adjacent sentences whose cosine ≥ 0.55,
    starting a new chunk on a "semantic break". Falls back to
    SentenceStrategy when sentence count is too low (< 5).
    Uses the *same* embedding provider as cfg.embedding.
    """
```

A single shared `Tokenizer` (tiktoken `cl100k_base` by default; override per provider in `ChunkingParams.tokenizer`) is passed in so token counts are consistent across strategies.

---

## 6. Module Algorithm

```
ChunkingAnalyzer.run(ctx) → ModuleResult
─────────────────────────────────────────
0. Skip-check:
     If ctx.queries empty AND no ground_truth → log critical warning, return SKIPPED verdict.

1. Pre-pass — Semantic duplicates (deduplicates.py):
     a. Coarse-chunk corpus at 512 tokens (one-shot, used only for this pre-pass).
     b. Embed via cfg.embedding (cached → cheap on rerun).
     c. For each chunk, check approximate nearest neighbour in FAISS;
        flag pairs with cosine > 0.95 as duplicates.
     d. Persist to artefacts.duplicate_pairs.
     e. If duplicate ratio > 0.20, emit Warning("corpus.high_duplicates").

2. Build run grid (warm pass: 9 combos; or 48 if full_sweep).

3. For each ChunkingParams in grid (parallel up to cpu_workers):
     a. Chunk every Document with the selected strategy → list[Chunk].
     b. Embed all chunks (batched, cached by chunk.id).
     c. Build FAISS IndexFlatIP (cosine after L2-normalise).
     d. For each query in ctx.queries:
          - Embed the query (cached).
          - retrieve top-max(k_values) chunk_ids from FAISS.
          - score per-query: precision/recall/hit/ndcg/RR.
     e. Aggregate → MetricBundle.
     f. Compute dead-zone:
          retrieved_set = ⋃ retrieved chunk_ids
          dead_zone_ratio = (n_chunks - |retrieved_set|) / n_chunks
     g. Emit ChunkingRunResult.

4. (Default policy) Pick best (size, overlap) by `ndcg_at_5` from step 3.
   Run remaining strategies at that (size, overlap) point.

5. Pick global best run (max `ndcg_at_5`; ties → lowest `dead_zone_ratio`, then highest `recall_at_10`).

6. Build artefacts:
     - overlap_impact at best (strategy, size)
     - size_impact at best (strategy, overlap)
     - dead_zone_chunks (chunk IDs from best run, full chunk text included for export)

7. Verdict (verdict.py):
     v1 = verdict_for("ndcg_at_5", best.metrics.ndcg_at_k[5], thresholds)
     v2 = verdict_for("dead_zone_ratio", best.dead_zone_ratio, thresholds)
     final_level = max(v1.level, v2.level)  # CRITICAL > WARNING > GOOD

8. Recommendation:
     Recommendation(
       module="chunking",
       summary=f"Use {best.strategy} chunk_size={best.chunk_size} overlap={best.overlap_pct:.0%}",
       config_patch={
         "/chunking/strategy":   best.strategy,
         "/chunking/chunk_size": best.chunk_size,
         "/chunking/overlap_pct": best.overlap_pct,
       },
       expected_delta={
         "ndcg_at_5":   best.metrics.ndcg_at_k[5] - current.ndcg_at_5,
         "recall_at_10": best.metrics.recall_at_k[10] - current.recall_at_10,
       },
       confidence=_confidence_from(grid_size, n_queries),
       requires_full_rerun=True,   # changes downstream embeddings
     )

9. Return ModuleResult(verdict, metrics=best.metrics.flatten(), artefacts=...)
```

### 6.1 Confidence Calculation

```python
def _confidence_from(grid_size: int, n_queries: int) -> float:
    base = min(1.0, n_queries / 200.0)        # 200+ queries = full confidence
    grid_factor = min(1.0, grid_size / 12.0)  # 12 combos = full confidence
    return round(base * grid_factor, 2)
```

---

## 7. Dead-Zone Detector (`deadzone.py`)

```python
def compute_dead_zone(
    chunks: list[Chunk],
    retrieved_per_query: list[list[str]],
    *,
    min_hits: int = 1,
) -> DeadZoneReport:
    """
    chunk_id → number of times it appeared in any top-k retrieved list.
    dead = chunks whose retrieval count < min_hits.
    """

class DeadZoneReport(BaseModel):
    total_chunks: int
    retrieved_chunk_count: int
    dead_zone_count: int
    dead_zone_ratio: float
    dead_zone_chunk_ids: list[str]
    retrieval_distribution: dict[str, int]    # for histogram in HTML report
```

---

## 8. Duplicate Detector (`duplicates.py`)

```python
def find_semantic_duplicates(
    chunks: list[Chunk],
    embeddings: np.ndarray,    # (N, dim), L2-normalised
    *,
    threshold: float = 0.95,
    max_pairs: int = 1000,
) -> list[tuple[str, str, float]]:
    """
    Build FAISS IndexFlatIP, query top-2 for each chunk, return
    (id_a, id_b, cosine) pairs above threshold (id_a < id_b).
    Truncates at max_pairs to keep memory bounded.
    """
```

This is run only **once** per scan (in step 1), reusing the cheapest 512-token coarse chunking — not per-grid-combo.

---

## 9. Sample Output Mapping

Mapping of HLD §Module 1 output to data model fields:

| HLD line | Where it comes from |
|---|---|
| `chunk_size=256, overlap_pct=20%, strategy=Recursive  ndcg_at_5: 0.79` | `artefacts.best.params` + `artefacts.best.metrics.ndcg_at_k[5]` |
| `overlap_pct=0.0 → 0.65 / 0.1 → 0.72 / 0.2 → 0.76` | `artefacts.overlap_impact` |
| `Total chunks 4,821 / Retrieved 2,910 / Dead zone 1,911 (39.6%)` | `artefacts.best.dead_zone_*` |

---

## 10. Cost Model

```python
def estimate_cost_usd(self, ctx: ScanContext) -> float:
    n_chunks_per_strategy = ctx.corpus.total_chars // (avg_size_chars := 1500)
    n_combos = len(self._grid())
    n_query_embeds = len(ctx.queries)
    embed_calls = n_combos * n_chunks_per_strategy + n_query_embeds
    # apply provider's per-token rate; subtract cache hits estimate
    return self._embedder.estimate_cost(token_estimate=embed_calls * 256)
```

Reported in the pre-flight cost table (`scan` command, §5.3 of CLI LLD).

---

## 11. Configuration Knobs

In addition to the global config, this module reads a sub-block when present (otherwise defaults):

```yaml
modules:
  chunking:
    grid:
      strategies: [recursive, sentence]   # restrict (v1); semantic is v1.1
      chunk_sizes: [256, 512]
      overlap_pcts: [0.10, 0.20]
    full_sweep: false
    detect_duplicates: true
    duplicate_threshold: 0.95
```

---

## 12. Error Handling

| Failure | Behaviour |
|---|---|
| Strategy raises (e.g., spaCy missing) for one combo | Skip that combo, log `WARNING`, continue grid |
| Embedder fails for whole corpus | `ModuleError("chunking.embed_failed")` → CRITICAL verdict |
| All combos produce 0 NDCG | Verdict CRITICAL with remediation "Check ground truth quality" |
| Corpus has < 50 chunks at smallest chunk_size | `Warning("corpus.too_small")`, continue but cap confidence at 0.3 |

---

## 13. Testing Strategy

| Layer | Tests |
|---|---|
| Strategy unit | Each strategy on a fixture document → verify chunk boundaries, overlap correctness, total chars conserved |
| Grid execution | Mocked embedder; assert grid contains expected combos, parallel execution preserves results |
| Dead-zone | Synthetic case with known retrieved sets; expected ratio matches |
| Duplicate detector | Inject N near-duplicate chunks → expect N pairs |
| End-to-end | Tiny corpus (10 docs) + 5 hand-written queries + GT → assert best.params is `recursive/256/0.20` (or whatever fixtures encode) |
| Snapshot | `ChunkingArtefacts` JSON snapshot for fixture corpus |

---

## 14. Open Questions

1. **Token vs character chunks.** For multilingual corpora, characters are often more meaningful than tokens. Add `chunk_size_unit: "tokens" | "chars"` knob in v1.1.
2. **Adaptive grid.** Could we Bayesian-optimise the sweep instead of grid search? Out of scope for v1; would change `confidence` calculation.
3. **Per-document strategy.** Different document types in the same corpus may want different strategies (e.g., code vs prose). Defer.
