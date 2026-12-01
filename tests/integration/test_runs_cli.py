from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from arl.cli.main import app
from arl.importers.jsonl import load_jsonl
from arl.storage.repository import Repository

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


def _run_id(db: str) -> str:
    repo = Repository(db)
    run_id = repo.list_runs()[0].id
    repo.close()
    return run_id


def test_runs_inspect_by_prefix(tmp_path: Path) -> None:
    db = _seed_db(tmp_path)
    result = runner.invoke(app, ["runs", "inspect", _run_id(db)[:8], "--db", db])
    assert result.exit_code == 0, result.output
    assert "tool_call" in result.output


def test_runs_inspect_unknown(tmp_path: Path) -> None:
    db = _seed_db(tmp_path)
    result = runner.invoke(app, ["runs", "inspect", "nope", "--db", db])
    assert result.exit_code == 1


def test_runs_analyze(tmp_path: Path) -> None:
    db = _seed_db(tmp_path)
    result = runner.invoke(app, ["runs", "analyze", _run_id(db), "--db", db])
    assert result.exit_code == 0
    assert "Diagnosis: none" in result.output


def test_report_generate_writes_markdown(tmp_path: Path) -> None:
    db = _seed_db(tmp_path)
    out = tmp_path / "report.md"
    result = runner.invoke(
        app, ["report", "generate", _run_id(db), "--db", db, "--output", str(out)]
    )
    assert result.exit_code == 0, result.output
    text = out.read_text(encoding="utf-8")
    assert text.startswith("# Run report:")
    assert "## Trajectory" in text


def test_benchmark_list(tmp_path: Path) -> None:
    result = runner.invoke(app, ["benchmark", "list", "benchmarks"])
    assert result.exit_code == 0
    assert "smoke" in result.output


def test_benchmark_run_json(tmp_path: Path) -> None:
    db = str(tmp_path / "arl.db")
    result = runner.invoke(app, ["benchmark", "run", FIXTURE, "--db", db, "--json"])
    assert result.exit_code == 0
    assert '"task_id": "fixture-001"' in result.output


def test_benchmark_run_rejects_unknown_agent(tmp_path: Path) -> None:
    result = runner.invoke(app, ["benchmark", "run", FIXTURE, "--agent", "magic"])
    assert result.exit_code == 2


def test_benchmark_run_llm_requires_model(tmp_path: Path) -> None:
    result = runner.invoke(app, ["benchmark", "run", FIXTURE, "--agent", "llm"])
    assert result.exit_code == 2
    assert "--model" in result.output


def test_runs_list_filters(tmp_path: Path) -> None:
    db = _seed_db(tmp_path)
    assert "fixture-001" not in runner.invoke(app, ["runs", "list", "--db", db, "--failed"]).output
    assert (
        "fixture-001"
        in runner.invoke(app, ["runs", "list", "--db", db, "--task", "fixture-001"]).output
    )


def test_runs_export_round_trips(tmp_path: Path) -> None:
    db = _seed_db(tmp_path)
    out = tmp_path / "runs.jsonl"
    result = runner.invoke(app, ["runs", "export", str(out), "--db", db])
    assert result.exit_code == 0, result.output
    (trajectory,) = load_jsonl(out)
    assert trajectory.success is True


def test_runs_stats(tmp_path: Path) -> None:
    db = _seed_db(tmp_path)
    result = runner.invoke(app, ["runs", "stats", "--db", db])
    assert result.exit_code == 0
    assert "1/1 evaluated runs passed" in result.output


def test_runs_stats_empty(tmp_path: Path) -> None:
    result = runner.invoke(app, ["runs", "stats", "--db", str(tmp_path / "e.db")])
    assert "No evaluated runs" in result.output


def test_runs_delete(tmp_path: Path) -> None:
    db = _seed_db(tmp_path)
    run_id = _run_id(db)
    result = runner.invoke(app, ["runs", "delete", run_id[:8], "--db", db, "--yes"])
    assert result.exit_code == 0, result.output
    with Repository(db) as repo:
        assert repo.count_runs() == 0


def test_runs_delete_declined(tmp_path: Path) -> None:
    db = _seed_db(tmp_path)
    result = runner.invoke(app, ["runs", "delete", _run_id(db), "--db", db], input="n\n")
    assert result.exit_code == 1
    with Repository(db) as repo:
        assert repo.count_runs() == 1


def test_benchmark_validate_ok() -> None:
    result = runner.invoke(
        app, ["benchmark", "validate", "benchmarks/smoke", "benchmarks/transforms"]
    )
    assert result.exit_code == 0
    assert "tasks OK" in result.output


def test_benchmark_validate_reports_bad_suite(tmp_path: Path) -> None:
    (tmp_path / "bad.yaml").write_text("id: x\n", encoding="utf-8")
    result = runner.invoke(app, ["benchmark", "validate", str(tmp_path)])
    assert result.exit_code == 1


def test_benchmark_show() -> None:
    result = runner.invoke(app, ["benchmark", "show", "benchmarks/smoke", "smoke-001"])
    assert result.exit_code == 0
    assert "grader:" in result.output and "input.txt" in result.output


def test_benchmark_show_unknown_task() -> None:
    result = runner.invoke(app, ["benchmark", "show", "benchmarks/smoke", "nope"])
    assert result.exit_code == 1


def test_version_command() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.output.strip()
