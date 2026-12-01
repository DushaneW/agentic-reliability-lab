from __future__ import annotations

from pathlib import Path

import pytest

from arl.evaluation.benchmark import load_benchmark

FIXTURE_DIR = Path(__file__).resolve().parent.parent / "fixtures" / "mini_benchmark"


def test_load_benchmark_reads_all_yaml_files() -> None:
    tasks = load_benchmark(FIXTURE_DIR)
    assert len(tasks) == 1
    assert tasks[0].id == "fixture-001"


def test_load_benchmark_missing_dir_raises() -> None:
    with pytest.raises(FileNotFoundError):
        load_benchmark("/nonexistent/path/xyz")


def test_real_benchmark_suites_all_load() -> None:
    root = Path(__file__).resolve().parent.parent.parent / "benchmarks"
    if not root.is_dir():
        pytest.skip("benchmarks/ not generated in this environment")
    for suite in root.iterdir():
        if suite.is_dir() and list(suite.glob("*.yaml")):
            tasks = load_benchmark(suite)
            assert len(tasks) > 0


def test_load_benchmark_rejects_unknown_grader(tmp_path: Path) -> None:
    (tmp_path / "t.yaml").write_text(
        "id: t\ndescription: d\ncategory: coding\ndifficulty: easy\ngrader:\n  kind: vibes\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown grader kind"):
        load_benchmark(tmp_path)


def test_load_benchmark_rejects_duplicate_ids(tmp_path: Path) -> None:
    body = (
        "id: same\ndescription: d\ncategory: coding\ndifficulty: easy\n"
        "grader:\n  kind: file_exists\n  config:\n    path: a\n"
    )
    (tmp_path / "a.yaml").write_text(body, encoding="utf-8")
    (tmp_path / "b.yaml").write_text(body, encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate task ids"):
        load_benchmark(tmp_path)


def test_load_benchmark_empty_dir(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="No task YAML"):
        load_benchmark(tmp_path)
