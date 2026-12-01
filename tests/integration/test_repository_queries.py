from __future__ import annotations

from pathlib import Path

from arl.domain.evaluation import FailureCategory, FailureDiagnosis
from arl.domain.events import EventType, TrajectoryEvent
from arl.domain.metric import Metric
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


def test_list_runs_filters(tmp_path: Path) -> None:
    repo = Repository(tmp_path / "arl.db")
    _save(repo, "a", task_id="t1")
    _save(repo, "b", task_id="t2", status=RunStatus.FAILED)
    _save(repo, "c", task_id="t2")
    assert [r.id for r in repo.list_runs(task_id="t2")] == ["b", "c"]
    assert [r.id for r in repo.list_runs(status=RunStatus.FAILED)] == ["b"]
    assert len(repo.list_runs(limit=2)) == 2


def test_metrics_round_trip(tmp_path: Path) -> None:
    repo = Repository(tmp_path / "arl.db")
    repo.save_metric(Metric(run_id="r", name="latency", value=0.25))
    (metric,) = repo.list_metrics("r")
    assert (metric.name, metric.value) == ("latency", 0.25)


def test_delete_run_removes_dependents(tmp_path: Path) -> None:
    repo = Repository(tmp_path / "arl.db")
    _save(repo, "a")
    repo.save_events(
        [TrajectoryEvent(run_id="a", step_index=0, event_type=EventType.RUN_STARTED, payload={})]
    )
    repo.save_metric(Metric(run_id="a", name="x", value=1.0))
    assert repo.delete_run("a")
    assert repo.get_run("a") is None
    assert len(repo.get_trajectory("a")) == 0
    assert repo.list_metrics("a") == []


def test_delete_missing_run(tmp_path: Path) -> None:
    assert not Repository(tmp_path / "arl.db").delete_run("nope")


def test_list_failure_diagnoses(tmp_path: Path) -> None:
    repo = Repository(tmp_path / "arl.db")
    _save(repo, "a")
    repo.save_failure_diagnosis(
        FailureDiagnosis(run_id="a", category=FailureCategory.LOOPING_FAILURE, confidence=0.8)
    )
    (diagnosis,) = repo.list_failure_diagnoses()
    assert diagnosis.category == FailureCategory.LOOPING_FAILURE


def test_repository_context_manager(tmp_path: Path) -> None:
    with Repository(tmp_path / "arl.db") as repo:
        _save(repo, "a")
    with Repository(tmp_path / "arl.db") as repo:
        assert repo.count_runs() == 1
