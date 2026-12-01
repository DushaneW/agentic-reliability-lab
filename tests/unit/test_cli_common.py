from __future__ import annotations

from pathlib import Path

from arl.cli._common import resolve_run
from arl.domain.run import Run
from arl.storage.repository import Repository


def _repo_with(tmp_path: Path, *ids: str) -> Repository:
    repo = Repository(tmp_path / "arl.db")
    for run_id in ids:
        repo.save_run(Run(id=run_id, task_id="t", agent_name="reference"))
    return repo


def test_resolve_run_by_full_id(tmp_path: Path) -> None:
    repo = _repo_with(tmp_path, "abc123")
    run = resolve_run(repo, "abc123")
    assert run is not None and run.id == "abc123"


def test_resolve_run_by_unique_prefix(tmp_path: Path) -> None:
    repo = _repo_with(tmp_path, "abc123", "def456")
    run = resolve_run(repo, "ab")
    assert run is not None and run.id == "abc123"


def test_resolve_run_rejects_ambiguous_prefix(tmp_path: Path) -> None:
    repo = _repo_with(tmp_path, "abc123", "abd456")
    assert resolve_run(repo, "ab") is None


def test_resolve_run_unknown(tmp_path: Path) -> None:
    assert resolve_run(_repo_with(tmp_path), "zzz") is None
