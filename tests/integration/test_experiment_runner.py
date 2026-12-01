from __future__ import annotations

from pathlib import Path

from arl.agents.reference import FaultProfile
from arl.domain.experiment import ExperimentConfig, InterventionConfig
from arl.domain.task import Task
from arl.experiments.runner import run_experiment
from arl.reliability.model import ReliabilityModel
from arl.storage.repository import Repository


def _config() -> ExperimentConfig:
    return ExperimentConfig(name="t", agent_type="reference", benchmark_path="unused")


def test_clean_experiment_succeeds(sum_task: Task) -> None:
    result = run_experiment("exp-1", _config(), [sum_task, sum_task])
    assert result.success_rate == 1.0
    assert result.total_tasks == 2


def test_empty_task_list() -> None:
    result = run_experiment("exp-0", _config(), [])
    assert result.total_tasks == 0
    assert result.success_rate == 0.0


def test_early_stop_profile_fails(sum_task: Task) -> None:
    profile = FaultProfile(premature_termination_rate=1.0)
    result = run_experiment("exp-2", _config(), [sum_task], fault_profile=profile)
    assert result.failures == 1
    assert result.failure_category_counts == {"premature_termination": 1}


def test_results_are_persisted(sum_task: Task, tmp_path: Path) -> None:
    repo = Repository(tmp_path / "arl.db")
    run_experiment("exp-3", _config(), [sum_task], repo=repo)
    stored = repo.get_experiment_result("exp-3")
    assert stored is not None and stored.successes == 1
    assert len(repo.list_runs("exp-3")) == 1


def test_mean_tool_calls_counts_calls(sum_task: Task) -> None:
    result = run_experiment("exp-4", _config(), [sum_task])
    assert result.mean_tool_calls == 4.0


class _AlwaysFail(ReliabilityModel):
    def __init__(self) -> None:
        super().__init__()
        self.is_trained = True

    def predict_proba(self, feature_vector: list[float]) -> float:
        return 1.0


def test_interventions_are_applied_and_counted(sum_task: Task) -> None:
    config = _config().model_copy(
        update={"intervention": InterventionConfig(enabled=True, probability_threshold=0.5)}
    )
    result = run_experiment("exp-5", config, [sum_task], reliability_model=_AlwaysFail())
    assert result.intervention_count == 1
    assert result.failures == 1


def test_model_is_ignored_when_intervention_disabled(sum_task: Task) -> None:
    result = run_experiment("exp-6", _config(), [sum_task], reliability_model=_AlwaysFail())
    assert result.intervention_count == 0 and result.successes == 1
