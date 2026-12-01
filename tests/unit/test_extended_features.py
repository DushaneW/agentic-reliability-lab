from __future__ import annotations

from arl.agents.reference import ReferenceAgent
from arl.domain.run import Run
from arl.domain.task import Task
from arl.reliability.features import (
    EXTENDED_FEATURE_NAMES,
    extract_extended_features,
    extract_features,
)
from arl.runtime.runner import run_task


def test_extended_vector_has_all_names(sum_task: Task) -> None:
    outcome = run_task(sum_task, ReferenceAgent(), Run(task_id=sum_task.id, agent_name="reference"))
    vector = extract_extended_features(outcome.trajectory.events)
    assert len(vector.as_list()) == len(EXTENDED_FEATURE_NAMES)
    assert vector.values["write_attempts"] == 1.0
    assert vector.values["read_before_first_write"] == 1.0


def test_extended_features_extend_base_features(sum_task: Task) -> None:
    outcome = run_task(sum_task, ReferenceAgent(), Run(task_id=sum_task.id, agent_name="reference"))
    base = extract_features(outcome.trajectory.events).as_list()
    extended = extract_extended_features(outcome.trajectory.events).as_list()
    assert extended[: len(base)] == base
