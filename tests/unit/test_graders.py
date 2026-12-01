from __future__ import annotations

import pytest

from arl.domain.task import GraderSpec, TaskResult
from arl.evaluation.graders import _REQUIRED_CONFIG, grade, known_grader_kinds, validate_spec


def _result(files: dict[str, str] | None = None, reason: str = "agent_finished") -> TaskResult:
    return TaskResult(
        task_id="t",
        run_id="r",
        success=False,
        steps_taken=1,
        wall_time_seconds=0.0,
        terminated_reason=reason,
        output={"files": files or {}},
    )


def test_file_equals_ignores_surrounding_whitespace() -> None:
    spec = GraderSpec(kind="file_equals", config={"path": "o.txt", "expected": "hi"})
    assert grade(spec, _result({"o.txt": "hi\n"}))[0]


def test_file_equals_fails_on_missing_file() -> None:
    spec = GraderSpec(kind="file_equals", config={"path": "o.txt", "expected": "hi"})
    success, score, detail = grade(spec, _result())
    assert not success and score == 0.0
    assert "never created" in detail


def test_file_equals_is_case_sensitive() -> None:
    spec = GraderSpec(kind="file_equals", config={"path": "o.txt", "expected": "Hi"})
    assert not grade(spec, _result({"o.txt": "hi"}))[0]


def test_numeric_grader_accepts_value_within_tolerance() -> None:
    spec = GraderSpec(
        kind="numeric_file_equals", config={"path": "o.txt", "expected": 1.0, "tolerance": 0.01}
    )
    assert grade(spec, _result({"o.txt": "1.005"}))[0]


def test_numeric_grader_rejects_value_outside_tolerance() -> None:
    spec = GraderSpec(
        kind="numeric_file_equals", config={"path": "o.txt", "expected": 1.0, "tolerance": 0.01}
    )
    assert not grade(spec, _result({"o.txt": "1.02"}))[0]


def test_numeric_grader_rejects_non_number() -> None:
    spec = GraderSpec(kind="numeric_file_equals", config={"path": "o.txt", "expected": 1})
    success, _, detail = grade(spec, _result({"o.txt": "one"}))
    assert not success
    assert "does not contain a number" in detail


def test_numeric_grader_missing_file() -> None:
    spec = GraderSpec(kind="numeric_file_equals", config={"path": "o.txt", "expected": 1})
    assert not grade(spec, _result())[0]


def test_file_contains_finds_substring() -> None:
    spec = GraderSpec(kind="file_contains", config={"path": "o.txt", "contains": "ERROR"})
    assert grade(spec, _result({"o.txt": "line\nERROR here"}))[0]


def test_file_contains_missing_substring() -> None:
    spec = GraderSpec(kind="file_contains", config={"path": "o.txt", "contains": "ERROR"})
    assert not grade(spec, _result({"o.txt": "all good"}))[0]


def test_termination_reason_matches() -> None:
    spec = GraderSpec(kind="termination_reason", config={"reason": "timeout"})
    assert grade(spec, _result(reason="timeout"))[0]
    assert not grade(spec, _result(reason="agent_finished"))[0]


def test_unknown_grader_kind_raises() -> None:
    with pytest.raises(ValueError, match="Unknown grader kind"):
        grade(GraderSpec(kind="vibes"), _result())


def test_file_regex_search() -> None:
    spec = GraderSpec(kind="file_regex", config={"path": "o.txt", "pattern": r"\d{3}"})
    assert grade(spec, _result({"o.txt": "code 404 found"}))[0]
    assert not grade(spec, _result({"o.txt": "code 4"}))[0]


def test_file_regex_fullmatch() -> None:
    config = {"path": "o.txt", "pattern": r"\d+", "fullmatch": True}
    spec = GraderSpec(kind="file_regex", config=config)
    assert grade(spec, _result({"o.txt": "123\n"}))[0]
    assert not grade(spec, _result({"o.txt": "123 apples"}))[0]


def test_lines_equal_ordered() -> None:
    spec = GraderSpec(kind="lines_equal", config={"path": "o.txt", "expected": ["a", "b"]})
    assert grade(spec, _result({"o.txt": "a\nb\n"}))[0]
    assert not grade(spec, _result({"o.txt": "b\na"}))[0]


def test_lines_equal_unordered_counts_duplicates() -> None:
    config = {"path": "o.txt", "expected": "a\na\nb", "ordered": False}
    spec = GraderSpec(kind="lines_equal", config=config)
    assert grade(spec, _result({"o.txt": "b\na\na"}))[0]
    assert not grade(spec, _result({"o.txt": "b\na"}))[0]


def test_lines_equal_partial_score() -> None:
    spec = GraderSpec(kind="lines_equal", config={"path": "o.txt", "expected": ["a", "b"]})
    success, score, _ = grade(spec, _result({"o.txt": "a\nz"}))
    assert not success and score == 0.5


def test_file_absent() -> None:
    spec = GraderSpec(kind="file_absent", config={"path": "tmp.txt"})
    assert grade(spec, _result({"keep.txt": "x"}))[0]
    assert not grade(spec, _result({"tmp.txt": ""}))[0]


def test_file_exists() -> None:
    spec = GraderSpec(kind="file_exists", config={"path": "o.txt"})
    assert grade(spec, _result({"o.txt": ""}))[0]
    assert not grade(spec, _result())[0]


def test_json_file_equals_ignores_formatting() -> None:
    config = {"path": "o.json", "expected": {"a": 1, "b": [1, 2]}}
    spec = GraderSpec(kind="json_file_equals", config=config)
    assert grade(spec, _result({"o.json": '{"b": [1,2],\n "a": 1}'}))[0]


def test_json_file_equals_invalid_json() -> None:
    spec = GraderSpec(kind="json_file_equals", config={"path": "o.json", "expected": {}})
    success, _, detail = grade(spec, _result({"o.json": "{nope"}))
    assert not success and "not valid JSON" in detail


def test_numeric_range_bounds() -> None:
    spec = GraderSpec(kind="numeric_range", config={"path": "o.txt", "min": 1, "max": 2})
    assert grade(spec, _result({"o.txt": "1.5"}))[0]
    assert not grade(spec, _result({"o.txt": "2.5"}))[0]


def test_numeric_range_open_upper_bound() -> None:
    spec = GraderSpec(kind="numeric_range", config={"path": "o.txt", "min": 0})
    assert grade(spec, _result({"o.txt": "1e9"}))[0]


def test_steps_at_most() -> None:
    spec = GraderSpec(kind="steps_at_most", config={"max_steps": 1})
    assert grade(spec, _result())[0]
    over = _result().model_copy(update={"steps_taken": 5})
    assert not grade(spec, over)[0]


def test_all_of_requires_every_grader() -> None:
    spec = GraderSpec(
        kind="all_of",
        config={
            "graders": [
                {"kind": "file_exists", "config": {"path": "a"}},
                {"kind": "file_absent", "config": {"path": "b"}},
            ]
        },
    )
    assert grade(spec, _result({"a": "1"}))[0]
    success, score, _ = grade(spec, _result({"a": "1", "b": "2"}))
    assert not success and score == 0.5


def test_all_of_empty_list_fails() -> None:
    assert not grade(GraderSpec(kind="all_of", config={"graders": []}), _result())[0]


def test_any_of_accepts_alternatives() -> None:
    spec = GraderSpec(
        kind="any_of",
        config={
            "graders": [
                {"kind": "file_equals", "config": {"path": "o.txt", "expected": "6"}},
                {"kind": "file_equals", "config": {"path": "o.txt", "expected": "6.0"}},
            ]
        },
    )
    assert grade(spec, _result({"o.txt": "6.0"}))[0]
    assert not grade(spec, _result({"o.txt": "7"}))[0]


def test_validate_spec_accepts_good_spec() -> None:
    assert validate_spec(GraderSpec(kind="file_exists", config={"path": "a"})) == []


def test_validate_spec_reports_missing_keys() -> None:
    problems = validate_spec(GraderSpec(kind="file_equals", config={"path": "a"}))
    assert problems == ["file_equals is missing config key 'expected'"]


def test_validate_spec_recurses_into_composites() -> None:
    spec = GraderSpec(kind="all_of", config={"graders": [{"kind": "nope"}]})
    assert validate_spec(spec) == ["unknown grader kind 'nope'"]


def test_every_registered_grader_has_required_keys_entry() -> None:
    composites = {"all_of", "any_of"}
    assert set(known_grader_kinds()) - composites == set(_REQUIRED_CONFIG)
