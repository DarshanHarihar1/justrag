# 11 — Reporters LLD

> Detailed design for `justrag/reporters/`. Renders `ScanResult` to terminal (Rich), HTML (Jinja2 + Chart.js with Visual Query Debugger), and JSON (CI-friendly).

---

## 1. Goals

1. Provide three reporters — **terminal**, **html**, **json_out** — that all consume the same `ScanResult` and emit no side effects beyond writing files / stdout.
2. Render the HTML report fully **offline-capable** in v1; UMAP viewer support is added in v1.1.
3. Build the **Visual Query Debugger** in v1, with advanced polish/features deferred to v1.1.
4. Emit a **stable JSON schema** for CI/CD consumers including `ci_status`, `failed_thresholds`, and per-module results.
5. Keep reporter contracts stable in v1; richer EventBus-based streaming is deferred to v1.1.

---

## 2. Module Layout

```
reporters/
├── __init__.py
├── base.py                  # Reporter Protocol
├── terminal.py              # Rich-based progress + final summary
├── html.py                  # Jinja2 HTML report
├── json_out.py              # CI JSON
├── before_after.py          # shared logic for fix-output rendering
├── exports.py               # dead-zone / outliers / failing-queries JSON
├── templates/               # Jinja2 *.html.j2
│   ├── base.html.j2
│   ├── verdict_card.html.j2
│   ├── latency_budget.html.j2
│   ├── before_after.html.j2
│   ├── visual_debugger.html.j2
│   ├── umap.html.j2
│   ├── dead_zone.html.j2
│   └── connector_activity.html.j2
└── static/                  # vendored, no CDN
    ├── chart.umd.js
    ├── umap-viewer.js       # tiny canvas-based scatter plot
    ├── visual-debugger.js   # client-side filtering for query list
    └── styles.css
```

---

## 3. Reporter Protocol (`base.py`)

```python
class Reporter(Protocol):
    name: str
    async def render(self, result: ScanResult, *, output: Path) -> Path: ...
```

Each reporter is independent — none consumes the output of another. They all consume `ScanResult` (Core LLD §4.3) plus, for the HTML/JSON, the optional `traces.jsonl` file written by Module 4.

---

## 4. Terminal Reporter (`terminal.py`)

### 4.1 Progress During Scan

Uses orchestrator-driven progress callbacks in v1 (CLI LLD §9.2):

```python
class TerminalRunReporter:
    def __init__(self, console: Console):
        self._progress = Progress(...)            # Rich Progress
        self._tasks: dict[str, TaskID] = {}

    def on_module_start(self, module: str, total: int) -> None: ...
    def on_stage_progress(self, module: str, advance: int = 1) -> None: ...
    def on_module_end(self, result: ModuleResult) -> None: ...
    def on_cost_update(self, usd_total: float) -> None: ...
```

A persistent footer shows cumulative cost + elapsed time. Modules render their summary cards immediately on completion (not after the full run) so users see incremental output.

### 4.2 Final Summary

After all modules complete:

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  justrag Diagnostic Report — my_collection
  Corpus: ./docs/  |  Queries: 200  |  Lang: English
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Module Verdicts:
  Chunking      ✗ Critical  ndcg_at_5: 0.61  (chunk_size=1024, overlap_pct=0%)
  Embedding     ✓ Good      ndcg_at_5: 0.84
  ...
```

Components in `terminal.py`:

```python
def render_summary(result: ScanResult, *, console: Console) -> None: ...
def render_module_card(mr: ModuleResult, *, console: Console) -> None: ...
def render_latency_budget(lb: LatencyBreakdown, *, console: Console) -> None: ...
def render_top_recommendations(result: ScanResult, *, n: int = 3) -> None: ...
def render_before_after(report: BeforeAfterReport, *, console: Console) -> None: ...
```

### 4.3 Color & Verdict Mapping

| `VerdictLevel` | Symbol | Rich style |
|---|---|---|
| `GOOD` | `✓` | `bold green` |
| `WARNING` | `⚠` | `bold yellow` |
| `CRITICAL` | `✗` | `bold red` |
| `SKIPPED` | `–` | `dim white` |

`NO_COLOR=1` env var disables color (Rich respects this natively).

### 4.4 Quiet Mode

`--quiet` reduces output to one line per module:

```
chunking: critical (ndcg_at_5=0.61)
embedding: good (ndcg_at_5=0.84)
...
```

---

## 5. HTML Reporter (`html.py`)

### 5.1 Page Structure

```
justrag_report.html (single self-contained file)
├── <header>   logo, run_id, timestamp, corpus path, language
├── §1 Module Verdicts        — cards (verdict_card.html.j2)
├── §2 Top Recommendations    — sorted by expected_delta
├── §3 Latency Budget         — stacked bar (Chart.js)
├── §4 Before/After           — present iff `justrag fix` ran (before_after.html.j2)
├── §5 Embedding Space        — UMAP scatter (umap-viewer.js, v1.1)
├── §6 Visual Query Debugger  — filterable query list (visual_debugger.html.j2)
├── §7 Dead Zone               — chunk table with previews
├── §8 Connector Activity     — per-provider stats
└── §9 Appendix               — full config snapshot, run metadata
```

`base.html.j2` defines the layout; section templates extend it. CSS is one ~400-line file (`styles.css`) — no Tailwind / framework — to keep the report under 500 KB compressed.

### 5.2 Build Pipeline

```python
class HtmlReporter:
    async def render(self, result: ScanResult, *, output: Path) -> Path:
        ctx = self._build_context(result)
        env = Environment(loader=PackageLoader("justrag.reporters"))
        html = env.get_template("base.html.j2").render(ctx)
        # Inline static/* files so the HTML is self-contained:
        html = self._inline_static(html, asset_root=Path(__file__).parent / "static")
        output.write_text(html, encoding="utf-8")
        return output

    def _build_context(self, result: ScanResult) -> HtmlContext: ...
    def _inline_static(self, html: str, *, asset_root: Path) -> str: ...
```

`HtmlContext` (Pydantic) holds derived view-model fields so templates contain no logic beyond loops/conditionals.

### 5.3 Charts

| Section | Chart type | Source data |
|---|---|---|
| Latency Budget | Chart.js stacked bar (one bar = one step's % share) | `LatencyBreakdown.steps` |
| Before/After | Chart.js grouped bar (groups = modules, two bars per group) | `BeforeAfterReport.diffs` |
| Embedding-template gap | Chart.js horizontal bar | `EmbeddingArtefacts.template_gaps` |
| ef_search sweep | Chart.js dual-axis line (recall + p95) | `VectorDBArtefacts.ef_sweep` |
| UMAP (v1.1) | Custom canvas scatter (`umap-viewer.js`, ~200 lines) coloured by source doc | `EmbeddingArtefacts.umap_coords` |

UMAP (v1.1) intentionally avoids Plotly (heavyweight) and SVG (slow at 1k+ points). The custom canvas viewer supports zoom/pan/tooltip and weighs <10 KB.

### 5.4 Self-Contained Output

The HTML file is **one file**. All JS/CSS/SVG icons are inlined at render time. Verified by:

1. Generating the report.
2. Running `chrome --offline` against it.
3. Asserting no network failures in DevTools.

### 5.5 Dark Mode

Default light. Dark mode toggle in `<header>` switches `data-theme="dark"`; CSS variables drive colours. State persisted in `localStorage`.

---

## 6. Visual Query Debugger (`visual_debugger.html.j2`)

This is the centerpiece UX surface. From HLD §HTML Report & Visual Query Debugger:

```
Query: "What was the Q3 2023 revenue?"
─────────────────────────────────────────────────────────────
Retrieved Chunk #1  [cosine: 0.81]  ❌ Not relevant
┌──────────────────────────────────────────────────────────┐
│ "...total revenue increased significantly in Q3 2022..."│
└──────────────────────────────────────────────────────────┘
  Source: annual_report_2022.pdf, page 14
...
```

### 6.1 Data Source

The HTML embeds a JSON blob (`<script id="traces" type="application/json">...</script>`) built from `traces.jsonl`. Each entry follows `QueryTrace` (Module 4 LLD §3).

### 6.2 Client-Side Filters (`visual-debugger.js`)

No build step, no framework — vanilla JS (~250 lines):

- **By verdict:** ✅ correct (`recall_at_10` ≥ 1) / ❌ failed (`recall_at_10` = 0) / ⚠ partial.
- **By failure pattern:** matches `failure_clusters[*].pattern`.
- **By source document.**
- **Free-text search** over query text.

Filters are union-AND. Renders incrementally (virtual scrolling at 50 visible rows).

### 6.3 Per-Query Detail Block

```html
<article class="query" data-verdict="failed" data-pattern="numeric" data-source="annual_report_2022.pdf">
  <header>
    <span class="verdict failed">❌</span>
    <h3>{query.text}</h3>
    <span class="metric">recall_at_10: {{ query.metrics.recall_at_10 }}</span>
  </header>
  <ol class="retrieved">
    {% for c in query.retrieved %}
      <li class="{{ 'relevant' if c.chunk_id in query.relevant_chunk_ids else 'not-relevant' }}">
        <span class="rank">#{c.rank}</span>
        <span class="score">cosine: {{ '%.2f' | format(c.score) }}</span>
        <pre>{{ c.text | truncate(500) }}</pre>
        <small>{{ c.source }} {%- if c.page %}, page {{ c.page }}{% endif %}</small>
      </li>
    {% endfor %}
  </ol>
  {% if query.diagnosis %}
    <p class="diagnosis">{{ query.diagnosis }}</p>
  {% endif %}
</article>
```

### 6.4 Performance

- Up to 5,000 queries → JSON blob ~5 MB → still loads in <1 s.
- Hidden queries are removed from DOM via `display:none` (cheaper than removal/re-add) until filter changes; large filters use `requestIdleCallback` for chunked updates.
- Beyond 5,000 queries: a `--max-traces N` CLI flag truncates with a banner ("Showing first N of M; use export-failing-queries.json for full data").

### 6.5 Privacy

Per Module 6 LLD §13, embedded query/answer/chunk text is intentional. v1 includes a `--redact-text` flag that replaces text with hashes for sensitive corpora.

---

## 7. JSON Reporter (`json_out.py`)

### 7.1 Schema (stable v1)

```jsonc
{
  "schema_version": 1,
  "justrag_version": "0.5.0",
  "run_id": "01HV...",
  "started_at": "2026-05-04T10:23:11Z",
  "duration_ms": 247018,
  "config_path": "/abs/path/justrag.yaml",
  "config_hash": "sha256:...",
  "corpus": { "path": "...", "n_documents": 412, "language": "en" },
  "queries": { "n": 200, "source": "synth" | "user" },
  "ci_status": "pass" | "fail",
  "failed_thresholds": [
    { "metric": "ndcg_at_5", "module": "chunking", "value": 0.61, "threshold": 0.65 }
  ],
  "modules": {
    "chunking": {
      "verdict": { "level": "critical", "headline": "...", "metric": "ndcg_at_5", "value": 0.61 },
      "metrics": { "ndcg_at_5": 0.61, "recall_at_10": 0.71, "dead_zone_ratio": 0.396 },
      "duration_ms": 38421,
      "cost_usd": 0.0021,
      "warnings": [ ... ],
      "recommendations": [ ... ]
    },
    "embedding": { ... },
    ...
  },
  "total_cost_usd": 0.0832,
  "warnings": [ { "level": "critical", "source": "langdetect", "message": "..." } ]
}
```

### 7.2 CI Helpers

```python
def render(result: ScanResult, output: Path) -> Path: ...

def render_ci(result: ScanResult, output: Path) -> Path:
    """
    Slim CI summary at output/ci.json:
      {"status": "pass" | "fail",
       "failed_thresholds": [...],
       "verdicts": {"chunking": "critical", ...}}
    Single-purpose for CI greppability.
    """
```

The full and slim reports are both emitted by default (slim at `ci.json`; full at `scan_result.json`).

### 7.3 Schema Evolution

- `schema_version` bumps trigger a `MIGRATIONS.md` entry. Consumers MUST check `schema_version`.
- Within a major schema version, new fields are additive; renames are not allowed.
- A JSON Schema (draft 2020-12) is shipped under `reporters/schemas/scan_result.v1.json` and validated in tests.

---

## 8. Exports (`exports.py`)

Triggered by `justrag report --export-*` flags. Each export reads the persisted `ScanResult` + module artefacts and writes a focused JSON file.

| Export | Source | Output schema |
|---|---|---|
| `--export-dead-zones` | `ChunkingArtefacts.dead_zone_chunks` (with text) | `{"chunks": [{"chunk_id","text","source","page"}, ...]}` |
| `--export-outliers` | `EmbeddingArtefacts.health.outlier_chunk_ids` | similar |
| `--export-failing-queries` | `RetrievalArtefacts.traces` filtered by recall=0 | full QueryTrace per row |

---

## 9. Theming & Localisation

- All user-facing strings flow through `reporters/strings.py` (a tiny dict). v1 ships English only.
- A future i18n pass (`gettext`) is straightforward — modules already emit structured `Verdict`/`Recommendation` objects, not pre-formatted text.

---

## 10. Performance Targets

| Reporter | Time on a 200-query / 5k-chunk run |
|---|---|
| Terminal final summary | < 200 ms |
| HTML render | < 2 s (UMAP point inlining is the bottleneck) |
| JSON full | < 100 ms |
| Visual Debugger interactive load | < 1 s on Chrome on M2-class machine |

---

## 11. Configuration

```yaml
runtime:
  reporters:
    html:
      enabled: true
      output: ./justrag_out/justrag_report.html
      max_traces: 5000             # cap traces embedded in HTML
      redact_text: false
      theme: light                 # light | dark
    json:
      enabled: true
      output: ./justrag_out/scan_result.json
      ci_summary_output: ./justrag_out/ci.json
    terminal:
      colour: auto                 # auto | always | never
      progress: true
```

---

## 12. Error Handling

| Failure | Behaviour |
|---|---|
| Template render error | Catch, write a minimal fallback HTML with the error + raw `ScanResult` JSON; exit code 0 (scan succeeded, render didn't) |
| Static asset missing | Log CRITICAL, fall back to non-styled HTML |
| `traces.jsonl` missing or corrupt | Visual Debugger section omitted; banner shown |
| Output path not writable | Raise `JustragError` from CLI before render starts |

---

## 13. Testing Strategy

| Layer | Tests |
|---|---|
| Snapshot tests | `syrupy` snapshots of terminal final summary (with NO_COLOR=1) for fixture `ScanResult` |
| HTML | Render against fixture → verify `<title>`, every section heading, no `{{` template-not-rendered markers; `bs4` to query DOM |
| Self-contained HTML | Open with `playwright --offline`; assert no failed network requests; UMAP render checks apply in v1.1 |
| JSON schema | Validate against `scan_result.v1.json` with `jsonschema` |
| CI JSON | Threshold breach scenarios produce expected `ci_status`/`failed_thresholds` |
| Visual Debugger interactivity | `playwright` headless: load report, apply filter, assert visible row count |
| Performance | `pytest-benchmark` on HTML render of 5k-trace fixture; regression budget = 2 s |

---

## 14. Open Questions

1. **PDF report.** Some teams want to attach a one-pager PDF to PRs. `weasyprint` over the same HTML would work, but adds a heavy dep. Defer to v1.2 as an optional extra (`pip install justrag[pdf]`).
2. **Embed in dashboards.** A "headless" HTML mode (no `<html>` wrapper, just sections) for embedding in Confluence/Notion. v1.1.
3. **Diff between runs.** Comparing two `ScanResult` JSONs side-by-side ("did my new chunking change improve things?") would be a strong feature; lives in a future `justrag diff` command, not in reporters proper.
4. **Real-time streaming reporter.** Sending events to a remote dashboard (Grafana, Honeycomb) via OpenTelemetry — v1.1.
5. **Visual debugger polish.** Larger-scale virtualisation, richer interactions, and advanced clustering views — v1.1.
