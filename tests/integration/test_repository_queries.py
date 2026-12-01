from __future__ import annotations

from pathlib import Path

from arl.domain.run import Run, RunStatus
from arl.storage.repository import Repository


def _save(
    repo: Repository, run_id: str, task_id: str = "t", status: RunStatus = RunStatus.SUCCEEDED
) -> None:
    repo.save_run(Run(id=run_id, task_id=task_id, agent_name="reference", status=status))


def test_count_runs(tmp_path: Path) -> None:
    repo = Repository(tmp_path / "arl.db")
    assert repo.count_runs() == 0
    _save(repo, "a")
    _save(repo, "b")
    assert repo.count_runs() == 2
