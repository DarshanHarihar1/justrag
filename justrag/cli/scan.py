import asyncio
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

import typer

from justrag.cli._common import ConfigOpt, OutputDirOpt
from justrag.core.config import JustragConfig, load_config
from justrag.core.dataset import GroundTruth, Query, load_corpus, load_ground_truth, load_queries
from justrag.core.langdetect import detect_language
from justrag.core.orchestrator import run_scan_dry
from justrag.core.results import ScanContext
from justrag.reporters import HtmlReporter, JsonReporter, TerminalRunReporter
from justrag.core.synth import generate as generate_synth

def run(
    config: ConfigOpt = Path("justrag.yaml"),
    output: OutputDirOpt = Path("./justrag_out"),
    module: Annotated[
        list[str] | None,
        typer.Option("--module", "-m", help="Run only selected modules in dry scan."),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run/--no-dry-run", help="Run scan in dry mode."),
    ] = True,
    quiet: Annotated[bool, typer.Option("--quiet", "-q", help="Reduce terminal output.")] = False,
    html: Annotated[bool, typer.Option("--html/--no-html", help="Generate HTML report output.")] = True,
    max_traces: Annotated[int, typer.Option("--max-traces", help="Max traces embedded in HTML debugger.")] = 5000,
    redact_text: Annotated[bool, typer.Option("--redact-text", help="Redact query/chunk text in HTML report.")] = False,
) -> None:
    """Run a dry end-to-end scan orchestration flow."""
    if not dry_run:
        raise typer.BadParameter("Phase 3 supports dry-run mode only.")

    cfg: JustragConfig = load_config(config)
    corpus = load_corpus(cfg.corpus)
    queries: list[Query] = []
    ground_truth: GroundTruth | None = None

    config_dir = Path(config).resolve().parent
    generated_queries_path = cfg.evaluation.queries or (config_dir / "queries.json")
    generated_gt_path = cfg.evaluation.ground_truth or (config_dir / "gt.json")

    if cfg.evaluation.queries:
        queries = load_queries(cfg.evaluation.queries)
        if cfg.evaluation.ground_truth:
            ground_truth = load_ground_truth(cfg.evaluation.ground_truth)
    elif cfg.evaluation.queries is None:
        queries, ground_truth = asyncio.run(
            generate_synth(
                corpus,
                cfg,
                out_queries=generated_queries_path,
                out_gt=generated_gt_path,
            )
        )

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S%f")
    detected_language = detect_language(
        corpus.documents,
        min_confidence=cfg.runtime.langdetect_min_confidence,
    )
    context = ScanContext(
        config=cfg,
        config_path=Path(config).resolve(),
        corpus=corpus,
        queries=queries,
        ground_truth=ground_truth,
        detected_language=detected_language,
        cache_dir=cfg.runtime.cache_dir,
        run_id=run_id,
        started_at=datetime.now(timezone.utc),
    )
    result = run_scan_dry(context, modules=module)

    output.mkdir(parents=True, exist_ok=True)
    json_reporter = JsonReporter()
    result_path = output / "scan_result.json"
    asyncio.run(json_reporter.render(result, output=result_path))
    asyncio.run(json_reporter.render_ci(result, output=output / "ci.json"))
    modules_dir = output / "module_results"
    modules_dir.mkdir(parents=True, exist_ok=True)
    for module_name, module_result in result.module_results.items():
        (modules_dir / f"{module_name}.json").write_text(
            module_result.model_dump_json(indent=2),
            encoding="utf-8",
        )
    terminal_reporter = TerminalRunReporter(typer.get_text_stream("stdout"), quiet=quiet)
    asyncio.run(terminal_reporter.render(result, output=output / "terminal_summary.txt"))
    if html:
        html_reporter = HtmlReporter(max_traces=max_traces, redact_text=redact_text)
        asyncio.run(html_reporter.render(result, output=output / "justrag_report.html"))

    typer.echo(f"dry scan completed: run_id={result.run_id}")
    typer.echo(f"language={detected_language}")
    typer.echo(f"modules={','.join(result.module_results.keys())}")
    typer.echo(f"result={result_path}")
    if cfg.evaluation.queries is None:
        typer.echo(f"generated_queries={generated_queries_path}")
        typer.echo(f"generated_ground_truth={generated_gt_path}")
