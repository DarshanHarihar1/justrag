from typer.testing import CliRunner

import justrag
from justrag.cli.app import app


runner = CliRunner()


def test_import_package() -> None:
    assert isinstance(justrag.__version__, str)
    assert justrag.__version__


def test_help_shows_commands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "scan" in result.stdout
    assert "bench" in result.stdout
    assert "fix" in result.stdout
    assert "report" in result.stdout


def test_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert f"justrag {justrag.__version__}" in result.stdout
