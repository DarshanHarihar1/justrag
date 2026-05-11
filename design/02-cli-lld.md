# 02 — CLI LLD

> Detailed design for `justrag/cli/`. Defines every Typer command, its options, exit codes, and how it composes calls into the Core engine, modules, fix engine, and reporters.

---

## 1. Goals

1. Provide a single binary entrypoint (`justrag`) with sub-commands `scan`, `bench`, `fix`, `report`.
2. Map every CLI flag to an explicit override of the loaded `JustragConfig` — no hidden behaviour.
3. Be **CI-friendly**: deterministic output, structured exit codes, JSON-only mode.
4. Be **interactive-friendly**: Rich progress bars, cost confirmation prompts, colorised verdicts.
5. Stay a *thin* layer — all real work lives in `core/`, `modules/`, `fix/`, `reporters/`.

---

## 2. Package Layout

```
cli/
├── __init__.py
├── app.py            # root Typer app + entrypoint `main`
├── _common.py        # shared options (--config, --output, --quiet, ...)
├── scan.py           # `justrag scan`
├── bench.py          # `justrag bench <module>`
├── fix.py            # `justrag fix`
└── report.py         # `justrag report`
```

`pyproject.toml`:

```toml
[project.scripts]
justrag = "justrag.cli.app:main"
```

---

## 3. Root App (`cli/app.py`)

```python
import typer
from justrag.cli import scan, bench, fix, report
from justrag._version import __version__

app = typer.Typer(
    name="justrag",
    help="pytest for your RAG stack — diagnose, benchmark, optimise.",
    no_args_is_help=True,
    rich_markup_mode="rich",
    context_settings={"help_option_names": ["-h", "--help"]},
)

app.command(name="scan")(scan.run)
app.add_typer(bench.app, name="bench", help="Benchmark a single module")
app.command(name="fix")(fix.run)
app.command(name="report")(report.run)

@app.callback()
def root(
    version: bool = typer.Option(False, "--version", callback=_version_cb),
    log_level: str = typer.Option("INFO", "--log-level"),
    json_logs: bool = typer.Option(False, "--json-logs"),
    quiet: bool = typer.Option(False, "--quiet", "-q"),
):
    setup_logging(level=log_level, json_logs=json_logs, quiet=quiet)

def main() -> None:
    app()
```

---

## 4. Shared Options (`cli/_common.py`)

```python
ConfigOpt = Annotated[Path, typer.Option(
    "--config", "-c",
    exists=True, file_okay=True, dir_okay=False, readable=True,
    help="Path to justrag.yaml.",
    rich_help_panel="Inputs",
)]

OutputDirOpt = Annotated[Path, typer.Option(
    "--output", "-o",
    file_okay=False, dir_okay=True, writable=True,
    help="Output directory for reports & artefacts.",
    rich_help_panel="Outputs",
)]

CostBudgetOpt = Annotated[float | None, typer.Option(
    "--cost-budget",
    help="Abort if cumulative API cost would exceed this many USD.",
    rich_help_panel="Safety",
)]

OfflineOpt = Annotated[bool, typer.Option("--offline", help="Skip network calls.")]

YesOpt = Annotated[bool, typer.Option(
    "--yes", "-y", help="Auto-confirm prompts (cost, fix apply).",
)]
```

These decorators are reused across all sub-commands.

---

## 5. `justrag scan`

### 5.1 Signature

```python
def run(
    config: ConfigOpt,
    output: OutputDirOpt = Path("./justrag_out"),
    cost_budget: CostBudgetOpt = None,
    offline: OfflineOpt = False,
    yes: YesOpt = False,
    modules: Annotated[list[str] | None, typer.Option(
        "--module", "-m",
        help="Run only the named modules (repeatable).")] = None,
    full_corpus: Annotated[bool, typer.Option(
        "--full-corpus",
        help="Use full corpus instead of 1k sample for embedding/retrieval.")] = False,
    fail_on: Annotated[str | None, typer.Option(
        "--fail-on", help="critical|warning — exit non-zero on threshold breach.")] = None,
    threshold: Annotated[str | None, typer.Option(
        "--threshold",
        help='Override thresholds, e.g. "ndcg_at_5=0.65,hallucination_rate=0.10"')] = None,
    html: Annotated[bool, typer.Option("--html/--no-html")] = True,
    json_out: Annotated[Path | None, typer.Option("--json", help="Emit JSON report.")] = None,
    seed: Annotated[int | None, typer.Option("--seed")] = None,
) -> None:
    ...
```

### 5.2 Flow

```mermaid
flowchart TD
    A[load_config] --> B[apply CLI overrides]
    B --> C[load_corpus]
    C --> D[langdetect → warnings]
    D --> E{evaluation.queries set?}
    E -->|no| F[synth.generate BYOK]
    E -->|yes| G[load_queries + ground_truth]
    F --> H[build ScanContext]
    G --> H
    H --> I[estimate cost across modules]
    I --> J{cost ≤ budget OR yes?}
    J -->|no| K[prompt user]
    K -->|n| Z[exit 0]
    J -->|yes| L[orchestrator.run]
    L --> M[ScanResult assembled]
    M --> N[render terminal]
    M --> O[render html if --html]
    M --> P[render json if --json]
    M --> Q{--fail-on set?}
    Q -->|yes| R[evaluate_ci → exit 0/1]
    Q -->|no| S[exit 0]
```

### 5.3 Behaviour

- **BYOK:** `load_config` fails if required credentials are missing (e.g. `evaluation.synth` when `evaluation.queries` is unset). No built-in or free-model fallbacks — see Core LLD §1.1.
- **Module subset:** `--module chunking --module embedding` runs only those two; the orchestrator validates dependencies (e.g., running `retrieval` without `chunking` falls back to default chunk_size=512 with a `Warning`).
- **Full corpus:** sets `cfg.embedding.sample_size = None` (the validated "full corpus" value), propagated to Modules 1, 2, 4.
- **Judge optionality:** if `cfg.judge` is null, Module 6 is skipped and judge sections are omitted from reports/CI checks.
- **Cost confirmation:** if `cost_budget` *not* set and total estimate > $0.50, prompt; else proceed silently. `--yes` skips the prompt.
- **Exit codes:**

| Code | Meaning |
|---|---|
| 0 | Success (or CI threshold pass) |
| 1 | CI threshold breach (`--fail-on` triggered) |
| 2 | `ConfigError` / `CorpusError` (user-fixable input issue) |
| 3 | `ConnectorError` / `ProviderAuthError` |
| 4 | `CostBudgetError` |
| 130 | SIGINT (Ctrl-C) |

### 5.4 Output Layout

```
justrag_out/
├── justrag_report.html
├── scan_result.json
├── ci.json                    # CI summary (always emitted)
├── module_results/
│   ├── chunking.json
│   ├── embedding.json
│   └── ...
└── artefacts/
    ├── umap_coords.json
    ├── dead_zone.json
    └── failing_queries.json
```

---

## 6. `justrag bench`

A Typer sub-app — one command per benchable module, all sharing a base flow.

### 6.1 Sub-commands

| Sub-command | Module(s) it triggers | Notable extra flags |
|---|---|---|
| `embeddings` | M2 only | `--models`, `--full-corpus`, `--with-templates` |
| `reranker` | M5 only | `--compare cohere,bge`, `--baseline-only` |
| `vectordb` | M3 only | `--ef-sweep / --no-ef-sweep` |
| `chunking` | M1 only | `--strategies fixed,recursive,sentence`, `--chunk-sizes 128,256,512` |
| `retrieval` | M4 only | `--mode dense,sparse,hybrid` |
| `judge` | M6 only | `--answers-file`, `--metrics faithfulness,correctness` |

### 6.2 Common Flow

```python
async def _bench(module_name: str, ctx: ScanContext, **module_overrides) -> ModuleResult:
    module = registry.get(module_name)(**module_overrides)
    if not module.supports(ctx):
        raise ModuleError(code=f"{module_name}.unsupported", ...)
    result = await module.run(ctx)
    save_module_result(result, output / "module_results")
    render_terminal_single(result)
    return result
```

### 6.3 Example

```bash
justrag bench embeddings \
  --config justrag.yaml \
  --models openai-3-small,openai-3-large,bge-large \
  --full-corpus \
  --output ./bench_out
```

---

## 7. `justrag fix`

### 7.1 Signature

```python
def run(
    config: ConfigOpt,
    run_id: Annotated[str | None, typer.Option(
        "--run-id", help="Use a specific scan run (default: latest).")] = None,
    module: Annotated[list[str] | None, typer.Option(
        "--module", "-m", help="Apply fixes for these modules only.")] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Preview only.")] = False,
    yes: YesOpt = False,
    no_validate: Annotated[bool, typer.Option(
        "--no-validate", help="Skip post-fix validation rerun.")] = False,
) -> None: ...
```

### 7.2 Flow

```mermaid
sequenceDiagram
    participant User
    participant CLI as cli.fix
    participant FixE as fix.engine.FixEngine
    participant YAML as fix.rewriter
    participant Orch as scan orchestrator
    participant Rep as reporters

    User->>CLI: justrag fix
    CLI->>FixE: load_pending(run_id)
    FixE-->>CLI: list[Recommendation]
    CLI->>CLI: print proposed diff (rich)
    alt dry_run
        CLI-->>User: exit 0
    else
        CLI->>User: confirm? [y/N]
        User-->>CLI: y
        CLI->>YAML: backup justrag.yaml → .bak
        CLI->>YAML: write patches
        alt --no-validate
            CLI-->>User: done
        else
            CLI->>Orch: run_modules(only=affected, validation=True)
            Orch-->>CLI: after_results
            CLI->>FixE: diff(before, after)
            CLI->>Rep: render_before_after_terminal
            CLI->>Rep: render_before_after_html_section
            CLI-->>User: report
        end
    end
```

### 7.3 Validation Rerun

When `--no-validate` is **not** set, the CLI:

1. Runs only the modules whose recommendations were applied.
2. Vector DB and Reranker modules use their **measured** numbers; Chunking, Embedding, Retrieval re-validate against an **in-memory FAISS** index built from the new chunking + new embedding (faithful to HLD §Auto-Fix Engine).
3. The "before" numbers come from the persisted `ScanResult`; "after" are the freshly computed ones.

### 7.4 Exit Codes

| Code | Meaning |
|---|---|
| 0 | Fix applied & validation passed |
| 1 | Fix applied but validation showed regression in any metric |
| 2 | Config write failed / no pending fixes for run_id |

`--dry-run` always exits 0.

---

## 8. `justrag report`

### 8.1 Signature

```python
def run(
    run_id: Annotated[str | None, typer.Option("--run-id")] = None,
    output: Annotated[Path, typer.Option("--output", "-o")] = Path("./justrag_report.html"),
    export_dead_zones: Annotated[Path | None, typer.Option("--export-dead-zones")] = None,
    export_outliers: Annotated[Path | None, typer.Option("--export-outliers")] = None,
    export_failing: Annotated[Path | None, typer.Option("--export-failing-queries")] = None,
) -> None: ...
```

### 8.2 Behaviour

- `report` re-renders from the persisted `ScanResult` of a previous `scan` — does **not** rerun anything.
- Default `run_id` = latest under `~/.justrag/cache/runs/`.
- Each `--export-*` flag writes a separate JSON artefact derived from the existing run; these are produced fresh from `ModuleResult.artefacts` rather than re-computed.

---

## 9. Cross-Command Behaviour

### 9.1 Override Precedence

For every config field that has a CLI flag:

```
CLI flag  >  ENV var (justrag_*)  >  justrag.yaml  >  Pydantic default
```

Implementation: `_common.merge_overrides(cfg, **kwargs)` returns a new `JustragConfig` with explicit overrides applied, never mutating the loaded one.

### 9.2 Progress Reporting

v1 uses direct `Rich.Progress` updates from the orchestrator (local process only), with one task per module.

`EventBus`-based streaming is deferred to v1.1 so we can stabilise module/report contracts first.

### 9.3 Quiet Mode

`--quiet` suppresses all stdout except the final exit-code-relevant summary (one line per module). Useful for CI runners.

### 9.4 Signal Handling

- `SIGINT`: cancel running tasks via `asyncio.CancelledError`, persist whatever module results are complete, exit 130.
- `SIGTERM`: same.

---

## 10. Help Text Style

- Every command's `--help` is the canonical reference; no duplication of docs in README.
- Examples are embedded via Typer's `examples` parameter on each command:

```python
@app.command(
    name="scan",
    help=(
        "Run all diagnostics on a RAG pipeline.\n\n"
        "[bold]Examples[/bold]\n"
        "  $ justrag scan -c justrag.yaml\n"
        "  $ justrag scan -c justrag.yaml --fail-on critical\n"
        "  $ justrag scan -c justrag.yaml --module chunking --module retrieval"
    ),
)
```

---

## 11. Testing Strategy

| Layer | Tests |
|---|---|
| `typer.testing.CliRunner` | Every sub-command, every flag, exit codes, stdout/stderr separation |
| Snapshot | `--help` text snapshots via `syrupy` to catch unintended changes |
| End-to-end (mocked providers) | `justrag scan` against a fixtures corpus → assert `scan_result.json` schema and `ci.json` |
| Concurrency | `Ctrl-C` mid-scan persists partial results; resume not in v1 but partial state must survive |
| Override precedence | Property-style: for each field, varying source levels yield expected resolved value |

---

## 12. Open Questions

1. **Resume.** Should `scan --resume <run_id>` re-execute only failed/missing modules? Useful when a long scan is interrupted. Targeted v1.1.
2. **Watch mode.** `justrag scan --watch` reruns on file changes — out of scope for v1.
3. **Color in CI.** Detecting `CI=true` or `NO_COLOR` env vars to auto-disable color even when stdout is a TTY in some CI runners.
