from typing import Annotated

import typer


def run(
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Preview only.")] = False,
) -> None:
    """Apply recommendations from prior runs (implemented in later phases)."""
    _ = dry_run
    typer.echo("fix command scaffold is ready.")
