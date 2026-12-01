from __future__ import annotations

from arl.domain.events import EventType
from arl.telemetry.recorder import TrajectoryRecorder


def test_recorder_assigns_increasing_step_indices() -> None:
    recorder = TrajectoryRecorder("run-1")
    first = recorder.record(EventType.RUN_STARTED, {"kind": "run_lifecycle"})
    second = recorder.record(EventType.RUN_FINISHED, {"kind": "run_lifecycle"})
    assert (first.step_index, second.step_index) == (0, 1)


def test_recorder_tags_events_with_run_id() -> None:
    event = TrajectoryRecorder("run-9").record(EventType.RUN_STARTED, {})
    assert event.run_id == "run-9"


def test_recorder_redacts_string_payload_values() -> None:
    recorder = TrajectoryRecorder("r")
    event = recorder.record(EventType.TOOL_RESULT, {"result_summary": "token=abc", "n": 3})
    assert event.payload["result_summary"] == "[REDACTED]"
    assert event.payload["n"] == 3


def test_recorder_appends_to_trajectory() -> None:
    recorder = TrajectoryRecorder("r")
    recorder.record(EventType.RUN_STARTED, {})
    assert len(recorder.trajectory) == 1
