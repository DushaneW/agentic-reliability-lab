from __future__ import annotations

from arl.agents.reference import FaultProfile, ReferenceAgent
from arl.domain.events import EventType, TrajectoryEvent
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


def test_looping_run_has_long_identical_run(sum_task: Task) -> None:
    agent = ReferenceAgent(fault_profile=FaultProfile(repeat_action_rate=1.0))
    outcome = run_task(sum_task, agent, Run(task_id=sum_task.id, agent_name="reference"))
    looping = extract_extended_features(outcome.trajectory.events)
    clean_run = run_task(
        sum_task, ReferenceAgent(), Run(task_id=sum_task.id, agent_name="reference")
    )
    clean = extract_extended_features(clean_run.trajectory.events)
    assert clean.values["longest_identical_run"] == 1.0
    assert looping.values["longest_identical_run"] >= 3.0


def test_longest_error_streak_resets_on_success() -> None:
    def ev(i: int, t: EventType) -> TrajectoryEvent:
        return TrajectoryEvent(run_id="r", step_index=i, event_type=t, payload={})

    events = [
        ev(0, EventType.TOOL_ERROR),
        ev(1, EventType.TOOL_ERROR),
        ev(2, EventType.TOOL_RESULT),
        ev(3, EventType.TOOL_ERROR),
    ]
    assert extract_extended_features(events).values["longest_error_streak"] == 2.0
