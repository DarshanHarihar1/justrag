# 09 — Auto-Fix Engine LLD

> Detailed design for `justrag/fix/`. Stores per-module recommendations during `scan`, rewrites `justrag.yaml` on `fix`, validates the change with an in-memory FAISS rerun, and renders a before/after report.

---

## 1. Goals

1. Capture the best configuration found by each module during `scan` without coupling modules to the YAML writer.
2. Apply recommendations to `justrag.yaml` while preserving comments, key order, and quoting style.
3. **Always** create `justrag.yaml.bak` before modification and atomically rename on success.
4. Validate the changes with an in-memory FAISS rerun and surface a before/after report (terminal + HTML).
5. Be selectively applicable (`--module chunking`) and non-destructive (`--dry-run`).
6. Refuse to apply when `requires_full_rerun` recommendations conflict with `--module` subset.

---

## 2. Module Layout

```
fix/
├── __init__.py
├── engine.py             # FixEngine: store, load, apply, validate
├── rewriter.py           # YAML round-trip writer (ruamel.yaml)
├── diff.py               # before/after metric diff + Pareto check
└── store.py              # disk persistence under ~/.justrag/cache/runs/<run_id>/fix/
```

---

## 3. Data Models

```python
class FixState(str, Enum):
    PENDING = "pending"        # stored, not yet applied
    APPLIED = "applied"        # written to YAML
    VALIDATED = "validated"    # rerun complete, metrics recorded
    ROLLED_BACK = "rolled_back"

class Fix(BaseModel):
    run_id: str
    module: str
    recommendation: Recommendation     # source of truth (from core/results.py)
    state: FixState = FixState.PENDING
    applied_at: datetime | None = None
    after_metrics: dict[str, float] | None = None    # populated post-validation

class FixSet(BaseModel):
    run_id: str
    config_path: Path
    config_snapshot_before: dict[str, Any]
    fixes: list[Fix]

class FixDiff(BaseModel):
    module: str
    metric: str
    before: float
    after: float
    delta: float
    delta_pct: float
    direction: Direction              # higher_better / lower_better
    improved: bool

class BeforeAfterReport(BaseModel):
    run_id: str
    fixes_applied: list[Fix]
    diffs: list[FixDiff]
    overall_improved: bool             # all monitored metrics improved or unchanged
    backup_path: Path
```

---

## 4. FixEngine (`engine.py`)

```python
class FixEngine:
    def __init__(self, run_id: str, cache_dir: Path):
        self.run_id = run_id
        self.store = FixStore(cache_dir / "runs" / run_id / "fix")

    # Called by modules during `scan`
    def store_recommendation(self, rec: Recommendation) -> None:
        self.store.upsert(Fix(run_id=self.run_id, module=rec.module, recommendation=rec))

    # Called by `justrag fix`
    def load_pending(self, *, modules: list[str] | None = None) -> FixSet:
        fixes = self.store.list(state=FixState.PENDING)
        if modules:
            fixes = [f for f in fixes if f.module in modules]
        return FixSet(run_id=self.run_id, ..., fixes=fixes)

    async def apply(
        self,
        fix_set: FixSet,
        *,
        dry_run: bool = False,
        backup: bool = True,
    ) -> Path:
        """
        Returns path to backup file. Raises FixApplyError on failure.
        """

    async def validate(
        self,
        fix_set: FixSet,
        ctx: ScanContext,
    ) -> BeforeAfterReport:
        """
        Re-run the modules whose configs changed using an in-memory FAISS index
        for chunking/embedding/retrieval; for vectordb/reranker, re-measure
        against the live DB / live reranker connector.
        """
```

---

## 5. Recommendation → Config Patch

Every module emits `Recommendation.config_patch` as a JSON-pointer-style dict:

```python
{
    "/chunking/chunk_size": 256,
    "/chunking/overlap_pct": 0.20,
    "/chunking/strategy": "recursive",
}
```

The rewriter walks each pointer and replaces values. Pointer format is RFC 6901 (`/foo/bar/0`) so we can support arrays cleanly when needed (e.g., `/evaluation/k_values/0`).

```python
def apply_patches(yaml_doc: CommentedMap, patches: list[dict[str, Any]]) -> CommentedMap:
    """
    Each pointer must resolve to an existing path; auto-creating new paths
    is rejected (raise FixApplyError) — modules must only patch known fields.
    """
```

---

## 6. YAML Rewriter (`rewriter.py`)

`ruamel.yaml` is used in **round-trip** mode to preserve:

- Comments above and beside keys (`yaml.indent(mapping=2, sequence=4, offset=2)`).
- Original key ordering.
- Original quoting style (single, double, plain).
- Trailing newlines.

```python
class YamlRewriter:
    def __init__(self, path: Path): ...

    def load(self) -> CommentedMap: ...

    def write_with_backup(self, data: CommentedMap) -> Path:
        """
        1. shutil.copy2(self.path, self.path.with_suffix('.yaml.bak'))
        2. Write to a temp file in the same directory.
        3. os.replace(tmp, self.path)  — atomic on POSIX & NTFS.
        Returns backup path.
        """
```

Atomic rename guarantees we never leave a half-written `justrag.yaml` behind even on crash.

### 6.1 Conflict Detection

If the user has manually edited `justrag.yaml` between `scan` and `fix`, `FixEngine.apply()`:

1. Re-loads `justrag.yaml` and compares against `config_snapshot_before`.
2. If any of the **paths the fix targets** has changed, raises `FixApplyError("config.modified_since_scan", remediation="Re-run scan")`.
3. Other unrelated edits are tolerated and preserved.

---

## 7. Validation Rerun (`engine.validate`)

```mermaid
flowchart TD
    A[fix applied to YAML] --> B[load_config from updated YAML]
    B --> C{which modules changed?}
    C -->|chunking, embedding, retrieval| D[FAISS in-memory rerun]
    C -->|vectordb| E[re-measure live connector]
    C -->|reranker| F[re-run reranker against existing traces]
    C -->|judge| G[re-run judge on regenerated answers]
    D --> H[collect after_metrics]
    E --> H
    F --> H
    G --> H
    H --> I[diff vs before_metrics]
    I --> J[BeforeAfterReport]
```

### 7.1 In-Memory Validation Path

For chunking / embedding / retrieval changes:

```python
async def _faiss_validate(ctx, new_cfg) -> dict[str, dict[str, float]]:
    """
    1. Re-chunk corpus with new chunking params (cached if unchanged).
    2. Re-embed with new embedding params (cached per chunk_id, so changes only
       embed *new* chunks not present at old size).
    3. Build FAISS IndexFlatIP.
    4. Run query set, score MetricBundle.
    5. If retrieval.mode changed, re-run all 3 modes; pick new primary metrics.
    Returns {"chunking": {...}, "embedding": {...}, "retrieval": {...}}.
    """
```

This validation **does not** touch the user's vector DB — it gives a faithful estimate of what the change will do without requiring a re-ingest.

### 7.2 Live Validation Path

For `vectordb` and `reranker` recommendations:

- `vectordb.extra.ef_search` change → call `connector.set_ef_search(new)` and rerun the warm + ANN measurements.
- `reranker.provider/model` change → run M5's primary path against existing retrieval traces with the new reranker.

These changes are reversible: if `--no-validate` is passed and validation is skipped, the live config remains as written. If validation runs and shows regression, we keep the YAML change but report `overall_improved=False` and exit with code 1; the user can `cp justrag.yaml.bak justrag.yaml` to roll back.

---

## 8. Before/After Diff (`diff.py`)

```python
MONITORED_METRICS = {
    "chunking":  ["ndcg_at_5", "recall_at_10", "dead_zone_ratio"],
    "embedding": ["ndcg_at_5", "intra_cosine_mean", "query_doc_alignment"],
    "vectordb":  ["p95_warm_ms", "ann_recall"],
    "retrieval": ["ndcg_at_5", "recall_at_10", "n_zero_recall"],
    "reranker":  ["mrr", "precision_at_3"],
    "judge":     ["faithfulness", "hallucination_rate", "answer_correctness"],
    "latency":   ["p95_query_ms"],
}

def compute(
    before: dict[str, dict[str, float]],
    after:  dict[str, dict[str, float]],
) -> list[FixDiff]:
    """
    For each (module, metric) in MONITORED_METRICS where both before & after exist:
      delta_pct = (after - before) / max(|before|, ε) * 100
      direction = thresholds[metric].direction
      improved  = (after >= before) if higher_better else (after <= before)
    Sort by improved=False first (regressions surface to top).
    """

def overall_improved(diffs: list[FixDiff]) -> bool:
    """Every monitored metric improved or unchanged (within ε=1%)."""
```

The HLD's "Before / After Report" table is a direct rendering of `list[FixDiff]`.

---

## 9. CLI Integration

```mermaid
sequenceDiagram
    participant CLI as cli.fix
    participant Eng as fix.engine.FixEngine
    participant Rw as fix.rewriter.YamlRewriter
    participant Val as fix.engine._faiss_validate
    participant Term as reporters.terminal
    participant Html as reporters.html

    CLI->>Eng: load_pending(modules=...)
    Eng-->>CLI: FixSet
    CLI->>CLI: pretty-print proposed diff
    alt --dry-run
        CLI-->>User: exit 0
    else
        CLI->>Eng: apply(fix_set, backup=True)
        Eng->>Rw: write_with_backup(patched_doc)
        Rw-->>Eng: backup_path
        alt --no-validate
            Eng-->>CLI: BeforeAfterReport (no after metrics)
        else
            CLI->>Val: validate(fix_set, ctx)
            Val-->>CLI: BeforeAfterReport
        end
        CLI->>Term: render_before_after(report)
        CLI->>Html: append_section(report)
        CLI-->>User: exit 0 (or 1 if regression)
    end
```

---

## 10. Persistence Layout

Per-run state under `~/.justrag/cache/runs/<run_id>/fix/`:

```
fix/
├── recommendations.json         # FixSet pre-apply (state=pending)
├── applied.json                 # FixSet post-apply (state=applied)
├── before_after.json            # BeforeAfterReport (post-validation)
└── justrag.yaml.bak            # backup of original YAML
```

`fix.engine.FixEngine` is the only writer; reporters and CLI are read-only consumers.

---

## 11. Sample Output

Terminal:

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  justrag — Before vs After (justrag fix)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  Module       │ Metric     │ Before │ After  │ Delta
  ─────────────┼────────────┼────────┼────────┼───────
  Chunking     │ ndcg_at_5  │ 0.61   │ 0.76   │ +24.6% ✓
  Embedding    │ ndcg_at_5  │ 0.61   │ 0.81   │ +32.8% ✓
  Retrieval    │ ndcg_at_5  │ 0.71   │ 0.82   │ +15.5% ✓
  Retrieval    │ Zero-hits  │ 12     │ 3      │  -75%  ✓
  Reranker     │ MRR        │ 0.78   │ 0.78   │   —
  Latency      │ p95/query  │ 466ms  │ 198ms  │ -57.5% ✓

  Config changes written to: justrag.yaml
  Previous config backed up: justrag.yaml.bak
```

Field mapping:
- `Module / Metric / Before / After` ← `FixDiff.module / metric / before / after`
- `Delta` ← `FixDiff.delta_pct` formatted with sign
- `✓ / regression marker` ← `FixDiff.improved`

HTML:
- Grouped bar chart: one cluster per module, two bars each (before, after), via Chart.js. Rendered by `reporters/html.py` from the same `BeforeAfterReport`.

---

## 12. Configuration Knobs

```yaml
runtime:
  fix_validate: true              # default; --no-validate flag overrides
  fix_backup_keep: 5              # how many .bak files to retain
```

Backups are renamed `justrag.yaml.bak.<ULID>` and pruned to the last `fix_backup_keep` to preserve a small history.

---

## 13. Error Handling

| Failure | Behaviour |
|---|---|
| YAML write fails (permissions, disk full) | `FixApplyError("yaml.write_failed")`; backup not created; YAML untouched |
| Pointer in `config_patch` doesn't exist | `FixApplyError("patch.invalid_path", remediation="Module emitted bad recommendation; report bug")` |
| Config modified since scan (conflict) | `FixApplyError("config.modified_since_scan")` with diff in message; user re-runs `scan` |
| Validation step crashes | Keep YAML as written (already applied); report `overall_improved=None`; exit 1 |
| All recommendations rejected via `--module` filter that excludes them | Print "No applicable fixes" and exit 0 |

---

## 14. Testing Strategy

| Layer | Tests |
|---|---|
| `rewriter.write_with_backup` | YAML with comments + nested maps + arrays → patched output preserves comments; backup created; atomic replace simulated via `monkeypatch` |
| `engine.apply` conflict detection | Mutate snapshot mid-flow → assert `FixApplyError("config.modified_since_scan")` |
| `engine.validate` (chunking) | Mocked embedder + tiny corpus → assert before/after metrics match expected |
| `diff.compute` | Hand-built before/after dicts → expected deltas, improved flags, sorted regressions-first |
| `engine.apply --dry-run` | Yaml unchanged on disk; `FixSet.fixes[*].state` remains PENDING |
| End-to-end CLI | `scan` → mutate yaml externally → `fix` should refuse |

---

## 15. Open Questions

1. **Auto-rollback on regression.** Should validation regression trigger automatic restoration of `.bak`? Risky (silent rollback) — currently we surface the regression and let the user decide. v1.1 candidate via `--auto-rollback-on-regression`.
2. **Multi-fix transactionality.** If 5 fixes are applied and one has an invalid pointer, do we apply the other 4 or none? Current design = none (transactional). Re-evaluate after dogfooding.
3. **Live vector DB schema changes.** Some recommendations (e.g., switching embedding model) imply re-ingesting the vector DB. The fix engine surfaces this as a *human action required* note — it never re-ingests automatically. Document this clearly in the CLI prompt.
