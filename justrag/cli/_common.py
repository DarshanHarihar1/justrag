from pathlib import Path
from typing import Annotated

import typer

ConfigOpt = Annotated[
    Path,
    typer.Option(
        "--config",
        "-c",
        exists=False,
        file_okay=True,
        dir_okay=False,
        readable=True,
        help="Path to justrag.yaml.",
    ),
]

OutputDirOpt = Annotated[
    Path,
    typer.Option(
        "--output",
        "-o",
        file_okay=False,
        dir_okay=True,
        writable=True,
        help="Output directory for reports and artefacts.",
    ),
]

YesOpt = Annotated[
    bool,
    typer.Option(
        "--yes",
        "-y",
        help="Auto-confirm prompts.",
    ),
]
