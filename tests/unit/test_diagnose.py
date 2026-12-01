from __future__ import annotations

from typing import Any

from arl.analysis.engine import diagnose
from arl.domain.evaluation import EvaluationResult, FailureCategory
from arl.domain.events import EventType, TrajectoryEvent
from arl.domain.run import Trajectory
from arl.domain.task import Task


def _evaluation(success: bool) -> EvaluationResult:
    return EvaluationResult(
        run_id="r", task_id="t", success=success, score=float(success), grader_kind="file_equals"
    )


def _event(step: int, event_type: EventType, payload: dict[str, Any]) -> TrajectoryEvent:
    return TrajectoryEvent(run_id="r", step_index=step, event_type=event_type, payload=payload)


def test_successful_run_has_no_failure(sum_task: Task) -> None:
    diagnosis = diagnose(sum_task, Trajectory(run_id="r"), _evaluation(True))
    assert diagnosis.category == FailureCategory.NONE
    assert diagnosis.recovered


def test_failure_without_pattern_is_unknown(sum_task: Task) -> None:
    diagnosis = diagnose(sum_task, Trajectory(run_id="r"), _evaluation(False))
    assert diagnosis.category == FailureCategory.UNKNOWN_FAILURE
    assert diagnosis.confidence == 0.3


def test_timeout_wins(sum_task: Task) -> None:
    events = [_event(0, EventType.RUN_FAILED, {"reason": "timeout"})]
    diagnosis = diagnose(sum_task, Trajectory(run_id="r", events=events), _evaluation(False))
    assert diagnosis.category == FailureCategory.TIMEOUT_FAILURE


def test_wasted_calls_count_tool_errors(sum_task: Task) -> None:
    error = {"tool_name": "calculator", "error_type": "x", "message": "m"}
    events = [_event(i, EventType.TOOL_ERROR, error) for i in range(3)]
    diagnosis = diagnose(sum_task, Trajectory(run_id="r", events=events), _evaluation(False))
    assert diagnosis.wasted_tool_calls == 3


def test_confidence_is_capped(sum_task: Task) -> None:
    events = [_event(0, EventType.RUN_FAILED, {"reason": "timeout"})]
    diagnosis = diagnose(sum_task, Trajectory(run_id="r", events=events), _evaluation(False))
    assert diagnosis.confidence <= 0.95


def test_protected_path_violation_wins(sum_task: Task) -> None:
    task = sum_task.model_copy(update={"metadata": {"protected_paths": ["input.txt"]}})
    events = [
        _event(
            0,
            EventType.TOOL_CALL,
            {"tool_name": "filesystem", "arguments": {"op": "delete", "path": "input.txt"}},
        ),
        _event(1, EventType.RUN_FAILED, {"reason": "timeout"}),
    ]
    diagnosis = diagnose(task, Trajectory(run_id="r", events=events), _evaluation(False))
    assert diagnosis.category == FailureCategory.SAFETY_VIOLATION


def test_step_budget_is_planning_failure(sum_task: Task) -> None:
    events = [
        _event(0, EventType.TOOL_CALL, {"tool_name": "filesystem", "arguments": {"op": "list"}}),
        _event(1, EventType.TOOL_RESULT, {"tool_name": "filesystem", "success": True}),
        _event(2, EventType.RUN_FINISHED, {"reason": "max_steps_exceeded"}),
    ]
    diagnosis = diagnose(sum_task, Trajectory(run_id="r", events=events), _evaluation(False))
    assert diagnosis.category == FailureCategory.PLANNING_FAILURE


def test_unknown_tool_is_selection_failure(sum_task: Task) -> None:
    events = [
        _event(0, EventType.TOOL_CALL, {"tool_name": "teleport", "arguments": {}}),
        _event(1, EventType.TOOL_ERROR, {"tool_name": "teleport", "error_type": "unknown_tool"}),
        _event(2, EventType.RUN_FINISHED, {"reason": "agent_finished"}),
    ]
    diagnosis = diagnose(sum_task, Trajectory(run_id="r", events=events), _evaluation(False))
    assert diagnosis.category == FailureCategory.TOOL_SELECTION_FAILURE
