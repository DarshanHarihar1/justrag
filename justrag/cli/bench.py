import typer

app = typer.Typer(help="Benchmark a single module")


@app.callback(invoke_without_command=True)
def root() -> None:
    """Bench command group scaffold."""
