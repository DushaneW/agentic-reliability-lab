from __future__ import annotations

from typing import Any

from arl.domain.events import EventType, TrajectoryEvent
from arl.exporters.jsonl import trajectory_to_record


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
