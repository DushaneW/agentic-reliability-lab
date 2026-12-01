from __future__ import annotations

from arl.runtime.environment import VirtualFilesystem
from arl.tools.text import TextTool


def _tool(content: str = "INFO start\nERROR disk\nINFO ok\nERROR net\n") -> TextTool:
    return TextTool(VirtualFilesystem({"app.log": content}))


def test_grep_returns_matching_lines() -> None:
    result = _tool().run({"op": "grep", "path": "app.log", "pattern": "^ERROR"})
    assert result.success
    assert result.output == "ERROR disk\nERROR net"


def test_count_counts_matching_lines() -> None:
    assert _tool().run({"op": "count", "path": "app.log", "pattern": "INFO"}).output == "2"


def test_head_and_tail() -> None:
    tool = _tool()
    assert tool.run({"op": "head", "path": "app.log", "n": 1}).output == "INFO start"
    assert tool.run({"op": "tail", "path": "app.log", "n": 2}).output == "INFO ok\nERROR net"
    assert tool.run({"op": "tail", "path": "app.log", "n": 0}).output == ""


def test_replace_rewrites_file() -> None:
    fs = VirtualFilesystem({"a.txt": "cat hat cat"})
    result = TextTool(fs).run(
        {"op": "replace", "path": "a.txt", "pattern": "cat", "replacement": "dog"}
    )
    assert result.output == "replaced 2 occurrence(s) in a.txt"
    assert fs.read("a.txt") == "dog hat dog"


def test_invalid_pattern_is_an_argument_error() -> None:
    result = _tool().run({"op": "grep", "path": "app.log", "pattern": "("})
    assert not result.success
    assert (result.error or "").startswith("invalid_arguments")


def test_overlong_pattern_is_rejected() -> None:
    result = _tool().run({"op": "grep", "path": "app.log", "pattern": "a" * 500})
    assert not result.success


def test_missing_file_is_not_found() -> None:
    result = _tool().run({"op": "head", "path": "nope.log"})
    assert (result.error or "").startswith("not_found")


def test_unknown_op_and_bad_n() -> None:
    tool = _tool()
    assert not tool.run({"op": "explode", "path": "app.log"}).success
    assert not tool.run({"op": "head", "path": "app.log", "n": -1}).success
    assert not tool.run({"op": "head", "path": "app.log", "n": True}).success
