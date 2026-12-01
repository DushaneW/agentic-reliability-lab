"""Extracts a fixed-size numeric feature vector from a trajectory prefix.

Every feature here is computed purely from the event log — nothing peeks at
the final outcome. That's what makes "early warning" (predicting from a
partial trajectory) a meaningful test rather than a leak.
"""

from __future__ import annotations

from dataclasses import dataclass

from arl.domain.events import EventType, TrajectoryEvent

FEATURE_NAMES = [
    "trajectory_length",
    "tool_call_count",
    "tool_error_count",
    "tool_error_rate",
    "repeated_action_ratio",
    "action_diversity",
    "consecutive_error_pairs",
    "steps_since_last_error",
    "distinct_tools_used",
]


@dataclass(frozen=True)
class FeatureVector:
    values: dict[str, float]

    def as_list(self) -> list[float]:
        return [self.values[name] for name in FEATURE_NAMES]


def extract_features(events: list[TrajectoryEvent]) -> FeatureVector:
    tool_calls = [e for e in events if e.event_type == EventType.TOOL_CALL]
    tool_errors = [e for e in events if e.event_type == EventType.TOOL_ERROR]
    n_calls = len(tool_calls)

    signatures = [(c.payload.get("tool_name"), str(c.payload.get("arguments"))) for c in tool_calls]
    repeated = sum(1 for a, b in zip(signatures, signatures[1:], strict=False) if a == b)
    distinct_signatures = len(set(signatures))

    # Pairs of back-to-back failed tool calls. Computed over the sequence of
    # tool *outcomes*: in the raw log every error is preceded by its own
    # TOOL_CALL event, so two TOOL_ERROR events are never adjacent and a
    # raw-adjacency count is always 0.
    outcomes = [
        e.event_type
        for e in events
        if e.event_type in (EventType.TOOL_RESULT, EventType.TOOL_ERROR)
    ]
    consecutive_error_pairs = sum(
        1 for a, b in zip(outcomes, outcomes[1:], strict=False) if a == b == EventType.TOOL_ERROR
    )

    steps_since_last_error = float(len(events))
    for event in reversed(events):
        if event.event_type == EventType.TOOL_ERROR:
            steps_since_last_error = float(len(events) - 1 - event.step_index)
            break

    values = {
        "trajectory_length": float(len(events)),
        "tool_call_count": float(n_calls),
        "tool_error_count": float(len(tool_errors)),
        "tool_error_rate": len(tool_errors) / n_calls if n_calls else 0.0,
        "repeated_action_ratio": repeated / n_calls if n_calls else 0.0,
        "action_diversity": distinct_signatures / n_calls if n_calls else 0.0,
        "consecutive_error_pairs": float(consecutive_error_pairs),
        "steps_since_last_error": steps_since_last_error,
        "distinct_tools_used": float(len({s[0] for s in signatures})),
    }
    return FeatureVector(values=values)


EXTENDED_FEATURE_NAMES = [
    *FEATURE_NAMES,
    "longest_error_streak",
    "write_attempts",
    "read_before_first_write",
    "longest_identical_run",
]
"""Opt-in superset of FEATURE_NAMES.

The saved model format pins FEATURE_NAMES, so these are kept separate:
they are for experiments (e.g. `arl.reliability.crossval` with a custom
predictor), not for the default model.
"""


def _longest_error_streak(events: list[TrajectoryEvent]) -> int:
    longest = current = 0
    for e in events:
        if e.event_type == EventType.TOOL_ERROR:
            current += 1
            longest = max(longest, current)
        elif e.event_type == EventType.TOOL_RESULT:
            current = 0
    return longest


def _longest_identical_run(signatures: list[tuple[object, str]]) -> int:
    longest = current = 0
    previous: tuple[object, str] | None = None
    for sig in signatures:
        current = current + 1 if sig == previous else 1
        longest = max(longest, current)
        previous = sig
    return longest


def extract_extended_features(events: list[TrajectoryEvent]) -> FeatureVector:
    """FEATURE_NAMES plus the extra signals in EXTENDED_FEATURE_NAMES."""
    base = extract_features(events).values
    calls = [e for e in events if e.event_type == EventType.TOOL_CALL]
    signatures = [(c.payload.get("tool_name"), str(c.payload.get("arguments"))) for c in calls]

    def op(call: TrajectoryEvent) -> object:
        return (call.payload.get("arguments") or {}).get("op")

    writes = [c for c in calls if op(c) in ("write", "append")]
    first_write = writes[0].step_index if writes else None
    read_first = any(
        op(c) == "read" and (first_write is None or c.step_index < first_write) for c in calls
    )
    values = {
        **base,
        "longest_error_streak": float(_longest_error_streak(events)),
        "write_attempts": float(len(writes)),
        "read_before_first_write": 1.0 if read_first else 0.0,
        "longest_identical_run": float(_longest_identical_run(signatures)),
    }
    return ExtendedFeatureVector(values=values)


@dataclass(frozen=True)
class ExtendedFeatureVector(FeatureVector):
    def as_list(self) -> list[float]:
        return [self.values[name] for name in EXTENDED_FEATURE_NAMES]
