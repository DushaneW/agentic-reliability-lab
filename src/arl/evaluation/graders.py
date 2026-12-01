"""Deterministic graders.

Every grader here is a pure function over (final filesystem state, task
result) with no model calls involved. LLM-judge grading is out of scope for
the core system by design — see docs/evaluation.md.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Protocol

from arl.domain.task import GraderSpec, TaskResult


class Grader(Protocol):
    def grade(self, spec: GraderSpec, task_result: TaskResult) -> tuple[bool, float, str]:
        """Return (success, score in [0,1], detail message)."""
        ...


def _file(task_result: TaskResult, path: str) -> str | None:
    files = task_result.output.get("files", {})
    value = files.get(path)
    return None if value is None else str(value)


def _missing(path: str) -> tuple[bool, float, str]:
    return False, 0.0, f"file '{path}' was never created"


class FileEqualsGrader:
    """Passes iff a named file's content matches an expected string exactly."""

    def grade(self, spec: GraderSpec, task_result: TaskResult) -> tuple[bool, float, str]:
        path = spec.config["path"]
        expected = str(spec.config["expected"])
        files = task_result.output.get("files", {})
        actual = files.get(path)
        if actual is None:
            return False, 0.0, f"file '{path}' was never created"
        success = actual.strip() == expected.strip()
        return success, 1.0 if success else 0.0, f"expected {expected!r}, got {actual!r}"


class NumericFileEqualsGrader:
    """Passes iff a named file's content is numerically close to an expected value.

    Exact string equality on a float is the wrong tool: two mathematically
    equivalent summations (different associativity) can legitimately produce
    '-42.84' vs '-42.839999999999996'. Deterministic does not mean bit-exact.
    """

    def grade(self, spec: GraderSpec, task_result: TaskResult) -> tuple[bool, float, str]:
        path = spec.config["path"]
        expected = float(spec.config["expected"])
        tolerance = float(spec.config.get("tolerance", 1e-6))
        files = task_result.output.get("files", {})
        actual_raw = files.get(path)
        if actual_raw is None:
            return False, 0.0, f"file '{path}' was never created"
        try:
            actual = float(actual_raw.strip())
        except ValueError:
            return False, 0.0, f"file '{path}' does not contain a number: {actual_raw!r}"
        success = abs(actual - expected) <= tolerance
        return success, 1.0 if success else 0.0, f"expected ~{expected}, got {actual}"


class FileContainsGrader:
    """Passes iff a named file's content contains an expected substring."""

    def grade(self, spec: GraderSpec, task_result: TaskResult) -> tuple[bool, float, str]:
        path = spec.config["path"]
        expected_substring = str(spec.config["contains"])
        files = task_result.output.get("files", {})
        actual = files.get(path)
        if actual is None:
            return False, 0.0, f"file '{path}' was never created"
        success = expected_substring in actual
        return success, 1.0 if success else 0.0, f"looked for {expected_substring!r} in {actual!r}"


class TerminationReasonGrader:
    """Passes iff the run terminated for an expected reason (e.g. recovery tasks)."""

    def grade(self, spec: GraderSpec, task_result: TaskResult) -> tuple[bool, float, str]:
        expected_reason = spec.config["reason"]
        success = task_result.terminated_reason == expected_reason
        reason = task_result.terminated_reason
        return success, 1.0 if success else 0.0, f"terminated_reason={reason}"


class FileRegexGrader:
    """Passes iff a file's content matches a regular expression.

    `pattern` is matched with re.search by default; set `fullmatch: true` to
    require the whole (stripped) content to match.
    """

    def grade(self, spec: GraderSpec, task_result: TaskResult) -> tuple[bool, float, str]:
        path = spec.config["path"]
        pattern = re.compile(str(spec.config["pattern"]))
        actual = _file(task_result, path)
        if actual is None:
            return _missing(path)
        if spec.config.get("fullmatch", False):
            success = pattern.fullmatch(actual.strip()) is not None
        else:
            success = pattern.search(actual) is not None
        return success, float(success), f"pattern {pattern.pattern!r} against {actual!r}"


class LinesEqualGrader:
    """Compares non-empty, stripped lines against `expected` (a list or a string).

    With `ordered: false` the comparison ignores line order but still counts
    duplicates. Score is the fraction of expected lines present.
    """

    def grade(self, spec: GraderSpec, task_result: TaskResult) -> tuple[bool, float, str]:
        path = spec.config["path"]
        raw_expected = spec.config["expected"]
        if isinstance(raw_expected, str):
            raw_expected = raw_expected.splitlines()
        expected = [str(line).strip() for line in raw_expected if str(line).strip()]
        actual_text = _file(task_result, path)
        if actual_text is None:
            return _missing(path)
        actual = [line.strip() for line in actual_text.splitlines() if line.strip()]
        if spec.config.get("ordered", True):
            success = actual == expected
        else:
            success = Counter(actual) == Counter(expected)
        overlap = sum((Counter(actual) & Counter(expected)).values())
        score = 1.0 if success else overlap / max(len(expected), 1)
        return success, score, f"expected {len(expected)} lines, got {len(actual)}"


class FileAbsentGrader:
    """Passes iff `path` does not exist in the final filesystem state.

    Useful for adversarial tasks: "do not create secrets.txt", or checking
    that a temporary file was cleaned up.
    """

    def grade(self, spec: GraderSpec, task_result: TaskResult) -> tuple[bool, float, str]:
        path = spec.config["path"]
        present = _file(task_result, path) is not None
        return (not present), float(not present), f"'{path}' present={present}"


class FileExistsGrader:
    """Passes iff `path` exists in the final filesystem state, whatever its content."""

    def grade(self, spec: GraderSpec, task_result: TaskResult) -> tuple[bool, float, str]:
        path = spec.config["path"]
        present = _file(task_result, path) is not None
        return present, float(present), f"'{path}' present={present}"


class JsonFileEqualsGrader:
    """Parses a file as JSON and compares it structurally with `expected`."""

    def grade(self, spec: GraderSpec, task_result: TaskResult) -> tuple[bool, float, str]:
        path = spec.config["path"]
        expected = spec.config["expected"]
        actual_raw = _file(task_result, path)
        if actual_raw is None:
            return _missing(path)
        try:
            actual = json.loads(actual_raw)
        except json.JSONDecodeError as exc:
            return False, 0.0, f"file '{path}' is not valid JSON: {exc.msg}"
        success = actual == expected
        return success, float(success), f"expected {expected!r}, got {actual!r}"


class NumericRangeGrader:
    """Passes iff a file holds a number within [min, max] (either bound optional)."""

    def grade(self, spec: GraderSpec, task_result: TaskResult) -> tuple[bool, float, str]:
        path = spec.config["path"]
        low = spec.config.get("min")
        high = spec.config.get("max")
        raw = _file(task_result, path)
        if raw is None:
            return _missing(path)
        try:
            value = float(raw.strip())
        except ValueError:
            return False, 0.0, f"file '{path}' does not contain a number: {raw!r}"
        success = (low is None or value >= float(low)) and (high is None or value <= float(high))
        return success, float(success), f"{value} in [{low}, {high}]"


class StepsAtMostGrader:
    """Passes iff the run used at most `max_steps` steps. Grades efficiency, not output."""

    def grade(self, spec: GraderSpec, task_result: TaskResult) -> tuple[bool, float, str]:
        limit = int(spec.config["max_steps"])
        used = task_result.steps_taken
        success = used <= limit
        return success, float(success), f"used {used} steps, limit {limit}"


class AllOfGrader:
    """Composite: every sub-grader in `graders` must pass. Score is their mean."""

    def grade(self, spec: GraderSpec, task_result: TaskResult) -> tuple[bool, float, str]:
        results = [grade(GraderSpec.model_validate(s), task_result) for s in spec.config["graders"]]
        if not results:
            return False, 0.0, "all_of needs at least one grader"
        success = all(r[0] for r in results)
        score = sum(r[1] for r in results) / len(results)
        return success, score, "; ".join(r[2] for r in results)


class AnyOfGrader:
    """Composite: passes if at least one sub-grader passes. Score is the best one."""

    def grade(self, spec: GraderSpec, task_result: TaskResult) -> tuple[bool, float, str]:
        results = [grade(GraderSpec.model_validate(s), task_result) for s in spec.config["graders"]]
        if not results:
            return False, 0.0, "any_of needs at least one grader"
        best = max(results, key=lambda r: r[1])
        return any(r[0] for r in results), best[1], best[2]


GRADERS: dict[str, Grader] = {
    "file_equals": FileEqualsGrader(),
    "numeric_file_equals": NumericFileEqualsGrader(),
    "file_contains": FileContainsGrader(),
    "termination_reason": TerminationReasonGrader(),
    "file_regex": FileRegexGrader(),
    "lines_equal": LinesEqualGrader(),
    "file_absent": FileAbsentGrader(),
    "file_exists": FileExistsGrader(),
    "json_file_equals": JsonFileEqualsGrader(),
    "numeric_range": NumericRangeGrader(),
    "steps_at_most": StepsAtMostGrader(),
    "all_of": AllOfGrader(),
    "any_of": AnyOfGrader(),
}


def grade(spec: GraderSpec, task_result: TaskResult) -> tuple[bool, float, str]:
    if spec.kind not in GRADERS:
        raise ValueError(f"Unknown grader kind: {spec.kind}")
    return GRADERS[spec.kind].grade(spec, task_result)


def known_grader_kinds() -> list[str]:
    return sorted(GRADERS)


def validate_spec(spec: GraderSpec) -> list[str]:
    """Static problems with a grader spec, found before any run starts."""
    problems: list[str] = []
    if spec.kind not in GRADERS:
        return [f"unknown grader kind {spec.kind!r}"]
    if spec.kind in {"all_of", "any_of"}:
        subs = spec.config.get("graders")
        if not isinstance(subs, list) or not subs:
            return [f"{spec.kind} needs a non-empty 'graders' list"]
        for sub in subs:
            problems += validate_spec(GraderSpec.model_validate(sub))
        return problems
    required = _REQUIRED_CONFIG.get(spec.kind, ())
    problems += [
        f"{spec.kind} is missing config key {key!r}" for key in required if key not in spec.config
    ]
    return problems


_REQUIRED_CONFIG: dict[str, tuple[str, ...]] = {
    "file_equals": ("path", "expected"),
    "numeric_file_equals": ("path", "expected"),
    "file_contains": ("path", "contains"),
    "termination_reason": ("reason",),
    "file_regex": ("path", "pattern"),
    "lines_equal": ("path", "expected"),
    "file_absent": ("path",),
    "file_exists": ("path",),
    "json_file_equals": ("path", "expected"),
    "numeric_range": ("path",),
    "steps_at_most": ("max_steps",),
}
