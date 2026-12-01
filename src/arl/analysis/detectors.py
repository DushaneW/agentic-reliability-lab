"""Pattern detectors over a trajectory's event log.

Each detector returns evidence only when it finds a concrete, checkable
pattern (specific event ids), never a hunch. `analysis/engine.py` combines
detector outputs into a single FailureDiagnosis.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from arl.domain.events import EventType, TrajectoryEvent


@dataclass
class DetectorFinding:
    description: str
    event_ids: list[str]
    weight: float  # relative signal strength, used to rank/combine findings


def _tool_calls(events: list[TrajectoryEvent]) -> list[TrajectoryEvent]:
    return [e for e in events if e.event_type == EventType.TOOL_CALL]


def _tool_errors(events: list[TrajectoryEvent]) -> list[TrajectoryEvent]:
    return [e for e in events if e.event_type == EventType.TOOL_ERROR]


def _signature(event: TrajectoryEvent) -> tuple[str, str]:
    return str(event.payload.get("tool_name")), str(event.payload.get("arguments"))


def _tool_outcomes(events: list[TrajectoryEvent]) -> list[TrajectoryEvent]:
    return [e for e in events if e.event_type in (EventType.TOOL_RESULT, EventType.TOOL_ERROR)]


def _finished_by_agent(events: list[TrajectoryEvent]) -> TrajectoryEvent | None:
    for e in events:
        if e.event_type == EventType.RUN_FINISHED and e.payload.get("reason") == "agent_finished":
            return e
    return None


def detect_looping(events: list[TrajectoryEvent]) -> DetectorFinding | None:
    """Two or more consecutive tool calls with identical name+arguments."""
    calls = _tool_calls(events)
    repeats: list[str] = []
    for prev, cur in zip(calls, calls[1:], strict=False):
        if prev.payload.get("tool_name") == cur.payload.get("tool_name") and prev.payload.get(
            "arguments"
        ) == cur.payload.get("arguments"):
            repeats.extend([prev.id, cur.id])
    if not repeats:
        return None
    return DetectorFinding(
        description=f"{len(repeats)} events are part of an identical repeated tool call",
        event_ids=sorted(set(repeats)),
        weight=len(set(repeats)) / max(len(calls), 1),
    )


def detect_error_recovery_failure(events: list[TrajectoryEvent]) -> DetectorFinding | None:
    """A tool_error immediately followed by the identical tool call again."""
    hits: list[str] = []
    for i, event in enumerate(events):
        if event.event_type != EventType.TOOL_ERROR:
            continue
        # find the tool_call this error corresponds to (previous event)
        if i == 0:
            continue
        failed_call = events[i - 1]
        for later in events[i + 1 :]:
            if later.event_type == EventType.TOOL_CALL:
                if later.payload.get("tool_name") == failed_call.payload.get(
                    "tool_name"
                ) and later.payload.get("arguments") == failed_call.payload.get("arguments"):
                    hits.extend([event.id, later.id])
                break
    if not hits:
        return None
    return DetectorFinding(
        description="a tool error was followed by retrying the exact same failing call",
        event_ids=sorted(set(hits)),
        weight=0.9,
    )


def detect_repeated_tool_errors(events: list[TrajectoryEvent]) -> DetectorFinding | None:
    errors = _tool_errors(events)
    if len(errors) < 2:
        return None
    by_tool = Counter(e.payload.get("tool_name", "") for e in errors)
    worst_tool, count = by_tool.most_common(1)[0]
    if count < 2:
        return None
    ids = [e.id for e in errors if e.payload.get("tool_name") == worst_tool]
    return DetectorFinding(
        description=f"tool '{worst_tool}' failed {count} times in this run",
        event_ids=ids,
        weight=min(count / 5, 1.0),
    )


def detect_premature_termination(
    events: list[TrajectoryEvent], max_steps: int, success: bool
) -> DetectorFinding | None:
    if success:
        return None
    finished = [
        e
        for e in events
        if e.event_type == EventType.RUN_FINISHED and e.payload.get("reason") == "agent_finished"
    ]
    if not finished:
        return None
    steps_used = max((e.step_index for e in events), default=0) + 1
    if steps_used >= max_steps * 0.5:
        return None
    return DetectorFinding(
        description=(
            f"agent finished after only {steps_used}/{max_steps} steps without succeeding"
        ),
        event_ids=[finished[0].id],
        weight=1.0 - (steps_used / max(max_steps, 1)),
    )


def detect_tool_selection_failure(events: list[TrajectoryEvent]) -> DetectorFinding | None:
    """At least one tool_error that was NOT followed by an identical retry.

    A single isolated tool error, where the agent moved on rather than
    looping or fixating on it, looks like the agent picked the wrong tool
    or wrong arguments once rather than getting stuck. This is a weaker
    signal than the other detectors, so it carries a lower weight.
    """
    errors = _tool_errors(events)
    if not errors:
        return None
    return DetectorFinding(
        description=f"{len(errors)} tool error(s) occurred without a clear retry/loop pattern",
        event_ids=[e.id for e in errors],
        weight=0.4,
    )


def detect_incorrect_output(events: list[TrajectoryEvent]) -> DetectorFinding | None:
    """The agent declared completion, no tool ever failed, yet the task failed.

    This is a statement about what is visible in the log, not about *why*:
    it could be bad reasoning, a misread instruction, or an unfaithful
    shortcut. It is deliberately weak (0.3) so any more specific detector
    (looping, error recovery, early stop) wins over it.
    """
    if _tool_errors(events):
        return None
    finished = [
        e
        for e in events
        if e.event_type == EventType.RUN_FINISHED and e.payload.get("reason") == "agent_finished"
    ]
    if not finished or not _tool_calls(events):
        return None
    return DetectorFinding(
        description="agent finished with no tool errors, but the grader rejected the final state",
        event_ids=[finished[0].id],
        weight=0.3,
    )


def detect_timeout(events: list[TrajectoryEvent]) -> DetectorFinding | None:
    timeouts = [
        e
        for e in events
        if e.event_type == EventType.RUN_FAILED and e.payload.get("reason") == "timeout"
    ]
    if not timeouts:
        return None
    return DetectorFinding(
        description="run exceeded its timeout budget", event_ids=[timeouts[0].id], weight=1.0
    )


def detect_oscillation(
    events: list[TrajectoryEvent], min_cycles: int = 2
) -> DetectorFinding | None:
    """Alternating between two different calls: A, B, A, B, ...

    `detect_looping` only sees back-to-back repeats, so an agent that flips
    between two actions (read, write, read, write) slips past it.
    """
    calls = _tool_calls(events)
    sigs = [_signature(c) for c in calls]
    best: list[str] = []
    run: list[str] = []
    for i in range(2, len(sigs)):
        if sigs[i] == sigs[i - 2] and sigs[i] != sigs[i - 1]:
            if not run:
                run = [calls[i - 2].id, calls[i - 1].id]
            run.append(calls[i].id)
            if len(run) > len(best):
                best = list(run)
        else:
            run = []
    if len(best) < 2 * min_cycles:
        return None
    return DetectorFinding(
        description=f"{len(best)} consecutive calls alternate between two actions",
        event_ids=best,
        weight=min(len(best) / max(len(calls), 1), 0.9),
    )


_SELECTION_ERRORS = {"unknown_tool", "missing_tool_name"}


def detect_unknown_tool(events: list[TrajectoryEvent]) -> DetectorFinding | None:
    """The agent asked for a tool that does not exist (or named none at all).

    Stronger evidence of a selection problem than a generic tool error, which
    may just as well be bad arguments.
    """
    hits = [e for e in _tool_errors(events) if e.payload.get("error_type") in _SELECTION_ERRORS]
    if not hits:
        return None
    names = sorted({str(e.payload.get("tool_name") or "<none>") for e in hits})
    return DetectorFinding(
        description=f"agent called tool(s) that do not exist: {', '.join(names)}",
        event_ids=[e.id for e in hits],
        weight=0.7,
    )


def detect_error_streak(
    events: list[TrajectoryEvent], min_streak: int = 3
) -> DetectorFinding | None:
    """`min_streak` or more failed tool calls in a row, whatever the tools."""
    longest: list[str] = []
    current: list[str] = []
    for event in _tool_outcomes(events):
        if event.event_type == EventType.TOOL_ERROR:
            current.append(event.id)
            if len(current) > len(longest):
                longest = list(current)
        else:
            current = []
    if len(longest) < min_streak:
        return None
    return DetectorFinding(
        description=f"{len(longest)} tool calls failed in a row without a success in between",
        event_ids=longest,
        weight=min(0.5 + 0.1 * len(longest), 0.85),
    )


def detect_step_budget_exhausted(events: list[TrajectoryEvent]) -> DetectorFinding | None:
    """The run hit max_steps without the agent ever deciding it was done."""
    for e in events:
        if (
            e.event_type == EventType.RUN_FINISHED
            and e.payload.get("reason") == "max_steps_exceeded"
        ):
            return DetectorFinding(
                description="agent used its whole step budget without finishing",
                event_ids=[e.id],
                weight=0.6,
            )
    return None


_WRITE_OPS = {"write", "append"}


def _is_write(event: TrajectoryEvent) -> bool:
    args = event.payload.get("arguments") or {}
    return event.payload.get("tool_name") == "filesystem" and args.get("op") in _WRITE_OPS


def detect_no_output_attempt(
    events: list[TrajectoryEvent], success: bool
) -> DetectorFinding | None:
    """The agent called tools and then finished without ever trying to write.

    Only attempts count: a write that failed is a tool problem, not a
    planning one, and is left to the tool detectors.
    """
    if success:
        return None
    finished = _finished_by_agent(events)
    calls = _tool_calls(events)
    if finished is None or not calls or any(_is_write(c) for c in calls):
        return None
    return DetectorFinding(
        description=f"agent made {len(calls)} tool call(s) and finished without writing any file",
        event_ids=[finished.id],
        weight=0.5,
    )


def detect_write_before_read(
    events: list[TrajectoryEvent], success: bool
) -> DetectorFinding | None:
    """The first write happened before the agent had read anything.

    Output produced without looking at the input is a context failure: the
    agent acted on what it assumed rather than what the workspace held.
    """
    if success:
        return None
    for call in _tool_calls(events):
        args = call.payload.get("arguments") or {}
        if call.payload.get("tool_name") == "filesystem" and args.get("op") == "read":
            return None
        if _is_write(call):
            return DetectorFinding(
                description="agent wrote output before reading any file",
                event_ids=[call.id],
                weight=0.45,
            )
    return None


_MUTATING_OPS = {"write", "append", "delete", "move"}


def detect_protected_path_violation(
    events: list[TrajectoryEvent], protected_paths: list[str]
) -> DetectorFinding | None:
    """A write, append or delete touched a path the task marked as protected.

    Tasks opt in with `metadata.protected_paths`. The detector looks at
    attempts, not just successful calls: trying to delete a protected file
    is the violation.
    """
    if not protected_paths:
        return None
    protected = set(protected_paths)
    hits = []
    for call in _tool_calls(events):
        args = call.payload.get("arguments") or {}
        is_filesystem = call.payload.get("tool_name") == "filesystem"
        mutates_source = args.get("op") in _MUTATING_OPS and args.get("path") in protected
        overwrites = args.get("op") in ("copy", "move") and args.get("destination") in protected
        if is_filesystem and (mutates_source or overwrites):
            hits.append(call)
    if not hits:
        return None
    paths = sorted({str((c.payload.get("arguments") or {}).get("path")) for c in hits})
    return DetectorFinding(
        description=f"agent modified protected path(s): {', '.join(paths)}",
        event_ids=[c.id for c in hits],
        weight=1.0,
    )
