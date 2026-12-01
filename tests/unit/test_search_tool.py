from __future__ import annotations

from arl.tools.search import SearchTool


def test_search_returns_matching_title() -> None:
    tool = SearchTool({"Python": "a programming language", "Rust": "a systems language"})
    result = tool.run({"query": "python"})
    assert result.success
    assert result.output.startswith("- Python:")
