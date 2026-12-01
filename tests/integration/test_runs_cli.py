from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from arl.cli.main import app

runner = CliRunner()
FIXTURE = "tests/fixtures/mini_benchmark"


def _seed_db(tmp_path: Path) -> str:
    db = str(tmp_path / "arl.db")
    result = runner.invoke(app, ["benchmark", "run", FIXTURE, "--db", db])
    assert result.exit_code == 0, result.output
    return db


def test_runs_list_shows_runs(tmp_path: Path) -> None:
    db = _seed_db(tmp_path)
    result = runner.invoke(app, ["runs", "list", "--db", db])
    assert result.exit_code == 0
    assert "fixture-001" in result.output


def test_runs_list_empty_db(tmp_path: Path) -> None:
    result = runner.invoke(app, ["runs", "list", "--db", str(tmp_path / "empty.db")])
    assert result.exit_code == 0
    assert "No runs found" in result.output
