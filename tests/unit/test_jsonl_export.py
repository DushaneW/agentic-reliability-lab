from __future__ import annotations

from pathlib import Path
from typing import Any

from arl.agents.reference import ReferenceAgent
from arl.domain.events import EventType, TrajectoryEvent
from arl.domain.run import Run
from arl.domain.task import Task
from arl.exporters.jsonl import dumps_record, trajectory_to_record
from arl.importers.jsonl import load_jsonl
from arl.runtime.runner import run_task


def _event(step: int, event_type: EventType, payload: dict[str, Any]) -> TrajectoryEvent:
    return TrajectoryEvent(run_id="r", step_index=step, event_type=event_type, payload=payload)


def test_pairs_calls_with_outcomes() -> None:
    events = [
        _event(
            0, EventType.TOOL_CALL, {"tool_name": "calculator", "arguments": {"expression": "1"}}
        ),
        _event(1, EventType.TOOL_RESULT, {"tool_name": "calculator", "result_summary": "1.0"}),
        _event(2, EventType.TOOL_CALL, {"tool_name": "filesystem", "arguments": {"op": "read"}}),
        _event(3, EventType.TOOL_ERROR, {"tool_name": "filesystem", "message": "not found"}),
    ]
    record = trajectory_to_record("r", events, success=False)
    assert record["steps"] == [
        {"tool": "calculator", "arguments": {"expression": "1"}, "result": "1.0"},
        {"tool": "filesystem", "arguments": {"op": "read"}, "error": "not found"},
    ]


def test_round_trip_through_importer(tmp_path: Path, sum_task: Task) -> None:
    outcome = run_task(sum_task, ReferenceAgent(), Run(task_id=sum_task.id, agent_name="reference"))
    record = trajectory_to_record("r1", outcome.trajectory.events, success=True)
    path = tmp_path / "out.jsonl"
    path.write_text(dumps_record(record) + "\n", encoding="utf-8")
    (imported,) = load_jsonl(path)
    assert imported.success is True
    native_calls = outcome.trajectory.of_type(EventType.TOOL_CALL)
    imported_calls = [e for e in imported.events if e.event_type == EventType.TOOL_CALL]
    assert len(imported_calls) == len(native_calls)


def test_trailing_call_without_outcome_is_kept() -> None:
    events = [_event(0, EventType.TOOL_CALL, {"tool_name": "search", "arguments": {}})]
    assert trajectory_to_record("r", events, None)["steps"] == [{"tool": "search", "arguments": {}}]
