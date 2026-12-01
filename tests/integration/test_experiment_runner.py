from __future__ import annotations

from arl.agents.reference import FaultProfile
from arl.domain.experiment import ExperimentConfig
from arl.domain.task import Task
from arl.experiments.runner import run_experiment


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
