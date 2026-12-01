from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from arl.cli.main import app
from arl.storage.repository import Repository

runner = CliRunner()


def test_experiment_run_and_compare(tmp_path: Path) -> None:
    db = str(tmp_path / "arl.db")
    first = runner.invoke(
        app, ["experiment", "run", "experiments/configs/baseline.yaml", "--db", db]
    )
    assert first.exit_code == 0, first.output
    assert "Interventions" in first.output
    repo = Repository(db)
    ids = [r.experiment_id for r in repo.list_runs()]
    repo.close()
    exp = ids[0]
    assert exp is not None
    compare = runner.invoke(app, ["experiment", "compare", exp, exp, "--db", db])
    assert compare.exit_code == 0
    assert "+0.00%" in compare.output


def test_intervention_config_requires_model(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        [
            "experiment",
            "run",
            "experiments/configs/noisy_agent_intervention.yaml",
            "--db",
            str(tmp_path / "arl.db"),
            "--model-path",
            str(tmp_path / "missing.json"),
        ],
    )
    assert result.exit_code == 1
    assert "no model" in result.output


def test_compare_unknown_experiment(tmp_path: Path) -> None:
    result = runner.invoke(app, ["experiment", "compare", "a", "b", "--db", str(tmp_path / "x.db")])
    assert result.exit_code == 1
