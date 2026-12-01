"""Export recorded trajectories as JSONL in the importer's schema.

The output of `trajectory_to_record` can be read back with
`arl.importers.jsonl.load_jsonl`, so runs recorded here can be scored by
other tools, or re-scored later, without the SQLite file.
"""

from __future__ import annotations

import json
from typing import Any

from arl.domain.events import EventType, TrajectoryEvent


def trajectory_to_record(
    run_id: str, events: list[TrajectoryEvent], success: bool | None
) -> dict[str, Any]:
    """One importer-compatible object: each tool call paired with its outcome."""
    steps: list[dict[str, Any]] = []
    pending: dict[str, Any] | None = None
    for event in events:
        if event.event_type == EventType.TOOL_CALL:
            if pending is not None:
                steps.append(pending)
            pending = {
                "tool": event.payload.get("tool_name", ""),
                "arguments": event.payload.get("arguments", {}),
            }
        elif event.event_type == EventType.TOOL_RESULT and pending is not None:
            pending["result"] = event.payload.get("result_summary", "")
            steps.append(pending)
            pending = None
        elif event.event_type == EventType.TOOL_ERROR and pending is not None:
            pending["error"] = event.payload.get("message") or "error"
            steps.append(pending)
            pending = None
    if pending is not None:
        steps.append(pending)
    return {"run_id": run_id, "success": success, "steps": steps}


def dumps_record(record: dict[str, Any]) -> str:
    return json.dumps(record, ensure_ascii=False, sort_keys=True)
