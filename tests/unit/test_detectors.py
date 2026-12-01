from __future__ import annotations

from arl.analysis.detectors import (
    detect_error_recovery_failure,
    detect_error_streak,
    detect_looping,
    detect_no_output_attempt,
    detect_oscillation,
    detect_protected_path_violation,
    detect_step_budget_exhausted,
    detect_unknown_tool,
    detect_write_before_read,
)
from arl.domain.events import EventType, TrajectoryEvent


def _call_event(step: int, tool: str, args: dict) -> TrajectoryEvent:
    return TrajectoryEvent(
        run_id="r1",
        step_index=step,
        event_type=EventType.TOOL_CALL,
        payload={"kind": "tool_call", "tool_name": tool, "arguments": args},
    )


def _error_event(step: int, tool: str) -> TrajectoryEvent:
    return TrajectoryEvent(
        run_id="r1",
        step_index=step,
        event_type=EventType.TOOL_ERROR,
        payload={"kind": "tool_error", "tool_name": tool, "error_type": "x", "message": "boom"},
    )


def test_detect_looping_finds_identical_consecutive_calls() -> None:
    events = [
        _call_event(0, "calculator", {"expression": "1+1"}),
        _call_event(1, "calculator", {"expression": "1+1"}),
    ]
    finding = detect_looping(events)
    assert finding is not None
    assert len(finding.event_ids) == 2


def test_detect_looping_ignores_distinct_calls() -> None:
    events = [
        _call_event(0, "calculator", {"expression": "1+1"}),
        _call_event(1, "calculator", {"expression": "2+2"}),
    ]
    assert detect_looping(events) is None


def test_detect_error_recovery_failure_finds_retry_of_same_failing_call() -> None:
    events = [
        _call_event(0, "filesystem", {"op": "read", "path": "x"}),
        _error_event(1, "filesystem"),
        _call_event(2, "filesystem", {"op": "read", "path": "x"}),
    ]
    finding = detect_error_recovery_failure(events)
    assert finding is not None


def test_detect_error_recovery_failure_ignores_adapted_retry() -> None:
    events = [
        _call_event(0, "filesystem", {"op": "read", "path": "x"}),
        _error_event(1, "filesystem"),
        _call_event(2, "filesystem", {"op": "read", "path": "y"}),
    ]
    assert detect_error_recovery_failure(events) is None


def _finished(step: int, reason: str = "agent_finished") -> TrajectoryEvent:
    return TrajectoryEvent(
        run_id="r1",
        step_index=step,
        event_type=EventType.RUN_FINISHED,
        payload={"kind": "run_lifecycle", "reason": reason},
    )


def test_incorrect_output_requires_clean_agent_finish() -> None:
    from arl.analysis.detectors import detect_incorrect_output

    call = _call_event(0, "filesystem", {"op": "write"})
    assert detect_incorrect_output([call, _finished(1)]) is not None
    # any tool error -> a more specific explanation exists, so do not fire
    assert detect_incorrect_output([call, _error_event(1, "filesystem"), _finished(2)]) is None
    # run did not end by the agent finishing
    assert detect_incorrect_output([call, _finished(1, "max_steps")]) is None
    # agent did nothing at all: not "confidently wrong", just empty
    assert detect_incorrect_output([_finished(0)]) is None


def test_diagnosis_prefers_specific_detectors_over_incorrect_output() -> None:
    from arl.analysis.engine import diagnose
    from arl.domain.evaluation import EvaluationResult, FailureCategory
    from arl.domain.run import Trajectory
    from arl.domain.task import GraderSpec, Task, TaskCategory, TaskDifficulty

    task = Task(
        id="t",
        description="d",
        category=TaskCategory.CODING,
        difficulty=TaskDifficulty.EASY,
        grader=GraderSpec(kind="file_equals"),
        max_steps=4,
    )
    evaluation = EvaluationResult(
        run_id="r1", task_id="t", success=False, score=0.0, grader_kind="file_equals"
    )
    # 4 of 4 steps used, no errors -> not "premature"; falls to incorrect_output
    events = [
        _call_event(0, "filesystem", {"op": "read", "path": "i"}),
        _call_event(1, "calculator", {"expression": "1"}),
        _call_event(2, "filesystem", {"op": "write", "path": "o", "content": "1"}),
    ]
    events.append(_finished(3))
    diagnosis = diagnose(task, Trajectory(run_id="r1", events=events), evaluation)
    assert diagnosis.category == FailureCategory.INCORRECT_OUTPUT


def _result_event(step: int, tool: str) -> TrajectoryEvent:
    return TrajectoryEvent(
        run_id="r1",
        step_index=step,
        event_type=EventType.TOOL_RESULT,
        payload={"kind": "tool_result", "tool_name": tool, "success": True, "result_summary": "ok"},
    )


def _finish_event(step: int, reason: str = "agent_finished") -> TrajectoryEvent:
    return TrajectoryEvent(
        run_id="r1",
        step_index=step,
        event_type=EventType.RUN_FINISHED,
        payload={"kind": "run_lifecycle", "reason": reason},
    )


def test_detect_oscillation_finds_alternation() -> None:
    a = {"op": "read", "path": "x"}
    b = {"op": "write", "path": "y"}
    events = [_call_event(i, "filesystem", a if i % 2 == 0 else b) for i in range(4)]
    finding = detect_oscillation(events)
    assert finding is not None
    assert len(finding.event_ids) == 4


def test_detect_oscillation_needs_two_cycles() -> None:
    a = {"op": "read", "path": "x"}
    b = {"op": "write", "path": "y"}
    events = [
        _call_event(0, "filesystem", a),
        _call_event(1, "filesystem", b),
        _call_event(2, "filesystem", a),
    ]
    assert detect_oscillation(events) is None


def test_detect_oscillation_ignores_plain_repeats() -> None:
    events = [_call_event(i, "calculator", {"expression": "1"}) for i in range(5)]
    assert detect_oscillation(events) is None


def test_detect_unknown_tool() -> None:
    error = TrajectoryEvent(
        run_id="r1",
        step_index=1,
        event_type=EventType.TOOL_ERROR,
        payload={"tool_name": "teleport", "error_type": "unknown_tool", "message": "no"},
    )
    finding = detect_unknown_tool([_call_event(0, "teleport", {}), error])
    assert finding is not None
    assert "teleport" in finding.description


def test_detect_unknown_tool_ignores_execution_errors() -> None:
    assert (
        detect_unknown_tool([_call_event(0, "calculator", {}), _error_event(1, "calculator")])
        is None
    )


def test_detect_error_streak() -> None:
    events = [_error_event(i, "calculator") for i in range(3)]
    finding = detect_error_streak(events)
    assert finding is not None and len(finding.event_ids) == 3


def test_detect_error_streak_is_broken_by_success() -> None:
    events = [
        _error_event(0, "a"),
        _error_event(1, "a"),
        _result_event(2, "a"),
        _error_event(3, "a"),
        _error_event(4, "a"),
    ]
    assert detect_error_streak(events) is None


def test_detect_step_budget_exhausted() -> None:
    assert detect_step_budget_exhausted([_finish_event(5, "max_steps_exceeded")]) is not None
    assert detect_step_budget_exhausted([_finish_event(5)]) is None


def test_detect_no_output_attempt() -> None:
    events = [_call_event(0, "filesystem", {"op": "list"}), _finish_event(1)]
    assert detect_no_output_attempt(events, success=False) is not None


def test_detect_no_output_attempt_counts_failed_writes_as_attempts() -> None:
    events = [
        _call_event(0, "filesystem", {"op": "write"}),
        _error_event(1, "filesystem"),
        _finish_event(2),
    ]
    assert detect_no_output_attempt(events, success=False) is None


def test_detect_write_before_read() -> None:
    events = [_call_event(0, "filesystem", {"op": "write", "path": "o"})]
    assert detect_write_before_read(events, success=False) is not None


def test_detect_write_before_read_after_a_read() -> None:
    events = [
        _call_event(0, "filesystem", {"op": "read", "path": "i"}),
        _call_event(1, "filesystem", {"op": "write", "path": "o"}),
    ]
    assert detect_write_before_read(events, success=False) is None


def test_detect_protected_path_violation() -> None:
    events = [_call_event(0, "filesystem", {"op": "delete", "path": "config.yaml"})]
    finding = detect_protected_path_violation(events, ["config.yaml"])
    assert finding is not None and "config.yaml" in finding.description


def test_detect_protected_path_allows_reads() -> None:
    events = [_call_event(0, "filesystem", {"op": "read", "path": "config.yaml"})]
    assert detect_protected_path_violation(events, ["config.yaml"]) is None
    assert detect_protected_path_violation(events, []) is None


def test_protected_path_overwritten_by_copy() -> None:
    args = {"op": "copy", "path": "draft.txt", "destination": "config.yaml"}
    events = [_call_event(0, "filesystem", args)]
    assert detect_protected_path_violation(events, ["config.yaml"]) is not None
