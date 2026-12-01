from __future__ import annotations

from arl.tools.search import SearchTool


def test_search_returns_matching_title() -> None:
    tool = SearchTool({"Python": "a programming language", "Rust": "a systems language"})
    result = tool.run({"query": "python"})
    assert result.success
    assert result.output.startswith("- Python:")


def test_search_matches_body_text() -> None:
    tool = SearchTool({"Doc": "the answer is forty-two"})
    assert "Doc" in tool.run({"query": "answer"}).output


def test_search_without_hits_says_no_results() -> None:
    tool = SearchTool({"Doc": "nothing relevant"})
    assert tool.run({"query": "zebra"}).output == "no results"


def test_search_requires_a_query() -> None:
    result = SearchTool({}).run({})
    assert not result.success
    assert (result.error or "").startswith("invalid_arguments")


def test_search_caps_results_at_five() -> None:
    corpus = {f"doc{i}": "shared keyword" for i in range(8)}
    lines = SearchTool(corpus).run({"query": "keyword"}).output.splitlines()
    assert len(lines) == 5


def test_search_any_term_is_enough() -> None:
    tool = SearchTool({"A": "apples", "B": "bananas"})
    output = tool.run({"query": "apples bananas"}).output
    assert "A:" in output and "B:" in output
