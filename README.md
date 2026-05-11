# justrag

**Diagnostics and benchmarking toolkit for RAG stacks** — scan pipelines, measure modules, and inspect results from the CLI.

Requires **Python 3.11+**.

## Install

From the repository root:

```bash
pip install -e ".[dev]"
```

Or without dev tools:

```bash
pip install -e .
```

## CLI

Entry point: `justrag` (see `justrag.cli.app:main`).

| Command | Purpose |
|--------|---------|
| `justrag scan` | Run configured diagnostics across modules |
| `justrag bench` | Benchmark a single module (command group) |
| `justrag report` | Generate reports from scan output |
| `justrag fix` | Auto-fix / config rewrite workflows |

Global options include `--log-level`, `--json-logs`, and `-q` / `--quiet`. Use `justrag --help` and `justrag <command> --help` for details.

## Configuration and keys

justrag expects **bring-your-own-key (BYOK)** credentials for hosted embedding, reranker, and LLM providers. Configure keys and endpoints in your environment or provider-specific config; the tool does not ship shared API keys.

## Design docs

Low-level design, module boundaries, and the phased implementation plan live under [`design/`](design/README.md).

## Tests

```bash
pytest
```
