import asyncio
from pathlib import Path
from typing import Annotated

import typer

from justrag.core.results import ScanResult
from justrag.reporters import HtmlReporter, JsonReporter, TerminalRunReporter


def run(
    output: Annotated[Path | None, typer.Option("--output", "-o")] = None,
    input_path: Annotated[Path | None, typer.Option("--input", "-i")] = None,
    quiet: Annotated[bool, typer.Option("--quiet", "-q")] = False,
    html: Annotated[bool, typer.Option("--html/--no-html")] = True,
    max_traces: Annotated[int, typer.Option("--max-traces")] = 5000,
    redact_text: Annotated[bool, typer.Option("--redact-text")] = False,
) -> None:
    """Render reports from a prior scan output."""
    output_dir = output or Path("./justrag_out")
    output_dir.mkdir(parents=True, exist_ok=True)
    source = input_path or (output_dir / "scan_result.json")
    if not source.exists():
        raise typer.BadParameter(f"scan_result.json not found at: {source}")
    result = ScanResult.model_validate_json(source.read_text(encoding="utf-8"))
    json_reporter = JsonReporter()
    terminal_reporter = TerminalRunReporter(typer.get_text_stream("stdout"), quiet=quiet)
    asyncio.run(json_reporter.render(result, output=output_dir / "scan_result.json"))
    asyncio.run(json_reporter.render_ci(result, output=output_dir / "ci.json"))
    asyncio.run(terminal_reporter.render(result, output=output_dir / "terminal_summary.txt"))
    if html:
        html_reporter = HtmlReporter(max_traces=max_traces, redact_text=redact_text)
        asyncio.run(html_reporter.render(result, output=output_dir / "justrag_report.html"))
    typer.echo(f"report rendered: {output_dir / 'scan_result.json'}")
