"""Text tool: line-oriented queries over files in the virtual filesystem.

Gives an agent grep/head/tail-style access without the shell tool, so tasks
can be solved (and failures analysed) without spawning processes. Patterns
are regular expressions, compiled with a length cap so a task file cannot
smuggle in a pathological pattern.
"""

from __future__ import annotations

import re
from typing import Any

from arl.runtime.environment import VirtualFileNotFoundError, VirtualFilesystem
from arl.tools.base import Tool, ToolError

_MAX_PATTERN = 200


def _compile(pattern: Any) -> re.Pattern[str]:
    if not isinstance(pattern, str) or not pattern:
        raise ToolError("'pattern' must be a non-empty string", "invalid_arguments")
    if len(pattern) > _MAX_PATTERN:
        raise ToolError(f"'pattern' longer than {_MAX_PATTERN} characters", "invalid_arguments")
    try:
        return re.compile(pattern)
    except re.error as exc:
        raise ToolError(f"invalid pattern: {exc}", "invalid_arguments") from exc


class TextTool(Tool):
    name = "text"
    description = (
        "Line-oriented text queries on sandbox files: grep(path, pattern), "
        "count(path, pattern), head(path, n), tail(path, n), "
        "replace(path, pattern, replacement)."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "op": {"type": "string", "enum": ["count", "grep", "head", "replace", "tail"]},
            "path": {"type": "string"},
            "pattern": {"type": "string"},
            "replacement": {"type": "string"},
            "n": {"type": "integer", "minimum": 0},
        },
        "required": ["op", "path"],
    }

    def __init__(self, fs: VirtualFilesystem) -> None:
        self.fs = fs

    def _read(self, path: Any) -> str:
        if not isinstance(path, str) or not path:
            raise ToolError("'path' is required", "invalid_arguments")
        try:
            return self.fs.read(path)
        except VirtualFileNotFoundError as exc:
            raise ToolError(f"File not found: {exc}", "not_found") from exc

    def execute(self, arguments: dict[str, Any]) -> str:
        op = arguments.get("op")
        handler = getattr(self, f"_op_{op}", None) if isinstance(op, str) else None
        if handler is None:
            raise ToolError(f"Unknown op '{op}'", "invalid_arguments")
        result: str = handler(arguments)
        return result

    def _op_grep(self, arguments: dict[str, Any]) -> str:
        pattern = _compile(arguments.get("pattern"))
        lines = self._read(arguments.get("path")).splitlines()
        return "\n".join(line for line in lines if pattern.search(line))

    def _op_count(self, arguments: dict[str, Any]) -> str:
        pattern = _compile(arguments.get("pattern"))
        lines = self._read(arguments.get("path")).splitlines()
        return str(sum(1 for line in lines if pattern.search(line)))

    def _n(self, arguments: dict[str, Any]) -> int:
        n = arguments.get("n", 10)
        if not isinstance(n, int) or isinstance(n, bool) or n < 0:
            raise ToolError("'n' must be a non-negative integer", "invalid_arguments")
        return n

    def _op_head(self, arguments: dict[str, Any]) -> str:
        n = self._n(arguments)
        return "\n".join(self._read(arguments.get("path")).splitlines()[:n])

    def _op_tail(self, arguments: dict[str, Any]) -> str:
        n = self._n(arguments)
        lines = self._read(arguments.get("path")).splitlines()
        return "\n".join(lines[len(lines) - n :]) if n else ""

    def _op_replace(self, arguments: dict[str, Any]) -> str:
        path = arguments.get("path")
        pattern = _compile(arguments.get("pattern"))
        replacement = arguments.get("replacement", "")
        if not isinstance(replacement, str):
            raise ToolError("'replacement' must be a string", "invalid_arguments")
        content, count = pattern.subn(replacement, self._read(path))
        self.fs.write(str(path), content)
        return f"replaced {count} occurrence(s) in {path}"
