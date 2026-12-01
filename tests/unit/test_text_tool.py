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
