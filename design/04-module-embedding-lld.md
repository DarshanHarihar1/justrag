# 04 — Module 2: Embedding Benchmarker LLD

> Detailed design for `justrag/modules/embedding/`. Ranks embedding models on the user's actual corpus, runs an embedding-space health check, surfaces UMAP coordinates for the HTML report, and accounts for instruction-tuned prompt templates.

---

## 1. Goals

1. Compare 2..N embedding models on the user's corpus + queries using a representative 1k-chunk sample (default).
2. Compute **embedding-space health**: intra-index similarity, outliers, query-document alignment.
3. Render UMAP coordinates coloured by document source for the HTML report (v1.1).
4. Apply per-model **instruction-tuned prompt templates** and report the gap between templated/raw runs.
5. Show a transparent **cost estimate** before any API calls and require explicit consent above a threshold.
6. Emit a `Recommendation` with the best model (and the matching `embedding.model` config patch).

---

## 2. Module Layout

```
modules/embedding/
├── __init__.py
├── module.py             # EmbeddingBenchmarker
├── sampler.py            # k-means representative sample
├── health.py             # intra-cosine, outliers, alignment
├── templates.py          # PROMPT_TEMPLATES + apply()
├── umap_proj.py          # UMAP fit + JSON dump (v1.1)
├── cost.py               # pre-flight estimator
└── report.py             # ranking & artefacts
```

---

## 3. Data Models

```python
class ModelKey(BaseModel, frozen=True):
    provider: str
    model: str
    @property
    def slug(self) -> str: return f"{self.provider}/{self.model}"

class EmbeddingHealth(BaseModel):
    intra_cosine_mean: float
    intra_cosine_std: float
    outlier_count: int
    outlier_chunk_ids: list[str]
    query_doc_alignment_mean: float
    n_chunks_evaluated: int

class EmbeddingRunResult(BaseModel):
    model: ModelKey
    metrics: MetricBundle                  # NDCG, Recall, Hit, MRR
    health: EmbeddingHealth
    avg_latency_ms: float
    cost_usd: float
    cost_per_1m_tokens: float
    is_local: bool
    prompt_template_used: str | None
    raw_metrics: MetricBundle | None       # without template, for gap report

class EmbeddingArtefacts(BaseModel):
    runs: list[EmbeddingRunResult]
    best: EmbeddingRunResult
    best_value: EmbeddingRunResult         # cheapest within ε of best NDCG
    sample_chunk_ids: list[str]
    umap_coords: list[UmapPoint]
    template_gaps: dict[str, float]        # model_slug → ndcg_with_template - ndcg_without
```

---

## 4. Default Model Roster

```python
DEFAULT_MODELS: list[ModelKey] = [
    ModelKey(provider="openai",      model="text-embedding-3-small"),
    ModelKey(provider="openai",      model="text-embedding-3-large"),
    ModelKey(provider="bge",         model="bge-large-en-v1.5"),       # local
    ModelKey(provider="bge",         model="bge-en-icl"),              # local
    ModelKey(provider="e5",          model="e5-instruct"),             # local
]
```

CLI override: `--models openai-3-small,bge-large` (uses the connector registry to resolve slugs).

---

## 5. Sampling Strategy (`sampler.py`)

```python
def representative_sample(
    chunks: list[Chunk], n: int, *,
    embedder: EmbedderConnector, seed: int = 42,
) -> list[Chunk]:
    """
    Cluster-and-pick:
      1. Embed *all* chunks with the user's primary embedder (cached).
      2. Run mini-batch k-means with k=n, seeded.
      3. Pick the chunk closest to each centroid → exactly n samples.
    Falls back to random sampling when len(chunks) ≤ n.
    """
```

Why k-means, not random: biased random sampling overweights frequent topics, hiding domain-specific failure modes. K-means yields one representative per latent topic, surfacing tails.

`sample_size` defaults to `cfg.embedding.sample_size` (1000). `--full-corpus` sets it to `len(chunks)`.

---

## 6. Cost Pre-Flight (`cost.py`)

```python
class CostEstimate(BaseModel):
    model: ModelKey
    n_tokens: int
    usd: float
    is_local: bool

def estimate(
    sample: list[Chunk], queries: list[Query], models: list[ModelKey],
) -> tuple[list[CostEstimate], float]:
    """
    For each model: tokens = sum(chunk.token_count) + sum(q.token_count)
                    cost   = registry.rate(model).input_per_1k * tokens / 1000
    Local models report $0.
    Returns (per-model rows, total).
    """
```

The CLI prints this table and prompts above `cost_budget` (or above $0.50 if budget unset). See HLD example output for format.

---

## 7. Embedding Health (`health.py`)

### 7.1 Intra-Index Similarity

```python
def intra_cosine_stats(
    embeddings: np.ndarray, *, sample_pairs: int = 5000, seed: int = 42,
) -> tuple[float, float]:
    """
    Mean & std of cosine between random chunk pairs (i ≠ j).
    Operating on L2-normalised vectors → dot product = cosine.
    Sampled for O(N) memory.
    """
```

Threshold mapping (from Core §8.1): `> 0.65 → CRITICAL` ("chunks too similar to distinguish").

### 7.2 Outliers

```python
def outliers(
    embeddings: np.ndarray, chunk_ids: list[str], *, sigma: float = 2.0,
) -> list[str]:
    """
    centroid = mean(embeddings)
    distances = ||emb_i - centroid||
    return ids where distance > mean + sigma * std
    """
```

### 7.3 Query–Document Alignment

```python
def query_doc_alignment(
    query_embeddings: np.ndarray,
    chunk_embeddings: np.ndarray,
    ground_truth: GroundTruth,
    chunk_id_index: dict[str, int],
) -> float:
    """
    For each query with a relevant chunk in ground_truth:
      sims = cos(q, relevant_chunk_emb_i)
      take max across relevant chunks (best-case alignment)
    Return mean across queries.
    """
```

This is run **per model** and embedded into `EmbeddingRunResult.health`.

---

## 8. Prompt Templates (`templates.py`)

```python
PROMPT_TEMPLATES: dict[str, dict[str, str]] = {
    "e5-instruct": {
        "query":   "Instruct: Represent this query for retrieval\nQuery: {text}",
        "passage": "Instruct: Represent this passage for retrieval\nPassage: {text}",
    },
    "bge-en-icl": {
        "query":   "Represent this sentence for searching relevant passages: {text}",
        "passage": "{text}",
    },
    "default": {"query": "{text}", "passage": "{text}"},
}

def apply(model: ModelKey, kind: Literal["query", "passage"], text: str) -> str:
    tpl = PROMPT_TEMPLATES.get(model.model) or PROMPT_TEMPLATES["default"]
    return tpl[kind].format(text=text)
```

Per the HLD: each templated model **also** runs without templates so the artefact records `template_gaps[model_slug] = ndcg_with - ndcg_without`. The HTML report renders this gap as a small inline bar per model.

---

## 9. UMAP Projection (`umap_proj.py`, v1.1)

```python
class UmapPoint(BaseModel):
    chunk_id: str
    x: float
    y: float
    source_doc: str         # for colouring
    text_preview: str       # first 120 chars for tooltip

def fit(
    embeddings: np.ndarray, chunks: list[Chunk], *,
    n_neighbors: int = 15, min_dist: float = 0.1, seed: int = 42,
) -> list[UmapPoint]: ...
```

Projection runs once for the **best** model only (not all candidates) — UMAP is the single most expensive step in this module. This projection is deferred to v1.1 and omitted from default v1 scans.

---

## 10. Module Algorithm

```
EmbeddingBenchmarker.run(ctx) → ModuleResult
─────────────────────────────────────────────
0. supports():
     return True   # always runnable

1. Build sample: representative_sample(list(ctx.chunk_store.values()), sample_size, primary_embedder)
   (the "primary_embedder" is whichever was used in Module 1's best run, or
    cfg.embedding if Module 1 hasn't run.)

2. Estimate cost across all candidate models; if exceeds budget → CostBudgetError
   (or prompt via CLI). Record CostEvent stream as we go.

3. For each model in candidates (parallel up to cfg.runtime.embedding_concurrency):
     a. Embed sample passages WITH templates.apply(passage).
     b. Embed queries WITH templates.apply(query).
     c. Build FAISS IndexFlatIP (sample only).
     d. Score per-query precision/recall/hit/ndcg/RR → MetricBundle.
     e. Health: intra_cosine, outliers, alignment (using sample + relevant chunks).
     f. Latency: average wall-clock per single-query embed call (separate timing run).
     g. Store EmbeddingRunResult.

4. For models with templates: also run a no-template pass; record
   template_gaps[model.slug] = ndcg_with - ndcg_without.
   (Stored as `raw_metrics` on the EmbeddingRunResult.)

5. Rank:
     best        = max ndcg_at_5
     best_value  = min cost_per_1m_tokens among runs whose ndcg_at_5 ≥ best.ndcg_at_5 - 0.03

6. UMAP (v1.1): umap_proj.fit(best.sample_embeddings, sample_chunks).

7. Verdict:
     v_quality   = verdict_for("ndcg_at_5", best.metrics.ndcg_at_k[5], thresholds)
     v_intra     = verdict_for("intra_cosine_mean", best.health.intra_cosine_mean, thresholds)
     v_alignment = verdict_for("query_doc_alignment", best.health.query_doc_alignment_mean, ...)
     verdict     = max-level among the three

8. Recommendation:
     If best.model != cfg.embedding:
         config_patch = {"/embedding/provider": best.model.provider,
                         "/embedding/model":    best.model.model}
         expected_delta = best.metrics - current.metrics
         requires_full_rerun = True   # downstream caches differ per model
     Else: no recommendation, just verdict.

9. Artefacts:
     EmbeddingArtefacts(runs, best, best_value, sample_chunk_ids,
                        umap_coords, template_gaps)
```

### 10.1 Latency Measurement

A dedicated 50-query single-call loop (sequential, no batching) measures user-perceived embedding latency for the per-query latency budget surfaced in Module 4. This is reported separately from throughput batched runs to avoid misrepresenting end-to-end RAG latency.

---

## 11. Cost & Budget Enforcement

`CostEvent` (Core §5.6) is emitted on every connector call. The orchestrator subtracts cumulative cost from `cfg.runtime.cost_budget_usd` after each batch; if exceeded, in-flight tasks are cancelled and `CostBudgetError` is raised. Already-completed model runs are kept and reported with a partial verdict.

---

## 12. Configuration Block

```yaml
modules:
  embedding:
    candidates:
      - {provider: openai, model: text-embedding-3-small}
      - {provider: openai, model: text-embedding-3-large}
      - {provider: bge,    model: bge-large-en-v1.5}
    sample_size: 1000
    full_corpus: false
    use_prompt_templates: true
    intra_cosine_pairs: 5000
    outlier_sigma: 2.0
    umap:
      n_neighbors: 15
      min_dist: 0.1
```

---

## 13. Error Handling

| Failure | Behaviour |
|---|---|
| Auth error on one provider | Mark that model's run as `Verdict(SKIPPED)`, continue with others |
| Cost overrun mid-run | Raise `CostBudgetError`; partial results reported |
| UMAP fails (rare, e.g., < `n_neighbors` chunks) | Log warning; UMAP coords omitted from artefacts; HTML viewer shows graceful "not available" |
| All candidates fail | `ModuleError("embedding.all_candidates_failed")` → CRITICAL verdict |

---

## 14. Sample Output Mapping

| HLD line | Field path |
|---|---|
| `text-embedding-3-large ndcg_at_5 0.84 …Verdict: ✓ Best` | `artefacts.runs[i].metrics.ndcg_at_k[5]` + ranking flag |
| `Mean intra cosine 0.71 ✗ Critical` | `artefacts.best.health.intra_cosine_mean` + verdict |
| `Outlier chunks 43 (0.9%)` | `artefacts.best.health.outlier_count` |
| `BGE-large gives 96% of OpenAI quality at $0` | derived in `report.py` from `best_value` |

---

## 15. Testing Strategy

| Layer | Tests |
|---|---|
| `sampler` | k-means coverage: every centroid yields a unique chunk; reproducible with seed |
| `health.intra_cosine_stats` | Hand-built embedding matrix → expected mean/std |
| `health.outliers` | Inject point at +5σ → must be flagged |
| `templates.apply` | All known models produce expected string; default fallback used |
| Module integration (mocked embedders) | 3 fake models, deterministic outputs → assert ranking, best_value calc, recommendation patch |
| `umap_proj` | Smoke test on 50 random vectors |
| Cost budget | Inject mid-run overrun; assert partial reporting |

---

## 16. Open Questions

1. **Matryoshka dimensions.** OpenAI 3-large supports configurable `dimensions`. Do we sweep across them in this module, or treat each dim as a separate `ModelKey`? Lean toward separate keys.
2. **MTEB cross-reference.** Should we fetch the model's MTEB score (offline JSON snapshot) to display alongside corpus-specific metrics? Useful "trust" signal.
3. **Hardware-aware latency.** GPU vs CPU local embedders give wildly different latencies. Should we detect and label?
