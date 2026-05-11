import typer

from justrag._version import __version__
from justrag.cli import bench, fix, report, scan
from justrag.core.logging import setup_logging

app = typer.Typer(
    name="justrag",
    help="pytest for your RAG stack - diagnose, benchmark, optimise.",
    no_args_is_help=True,
    context_settings={"help_option_names": ["-h", "--help"]},
)


def _version_cb(value: bool) -> None:
    if value:
        typer.echo(f"justrag {__version__}")
        raise typer.Exit()


@app.callback()
def root(
    version: bool = typer.Option(False, "--version", callback=_version_cb, is_eager=True),
    log_level: str = typer.Option("INFO", "--log-level"),
    json_logs: bool = typer.Option(False, "--json-logs"),
    quiet: bool = typer.Option(False, "--quiet", "-q"),
) -> None:
    _ = version
    setup_logging(level=log_level, json_logs=json_logs, quiet=quiet)


app.command(name="scan")(scan.run)
app.add_typer(bench.app, name="bench", help="Benchmark a single module")
app.command(name="fix")(fix.run)
app.command(name="report")(report.run)


def main() -> None:
    app()
