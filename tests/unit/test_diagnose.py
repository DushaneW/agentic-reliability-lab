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
