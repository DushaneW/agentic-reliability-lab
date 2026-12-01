from __future__ import annotations

import pytest

from arl.tools.base import ToolRegistry
from arl.tools.calculator import CalculatorTool
from arl.tools.search import SearchTool


def test_register_rejects_duplicate_names() -> None:
    registry = ToolRegistry()
    registry.register(CalculatorTool())
    with pytest.raises(ValueError, match="already registered"):
        registry.register(CalculatorTool())


def test_get_unknown_tool_raises_key_error() -> None:
    with pytest.raises(KeyError):
        ToolRegistry().get("missing")


def test_names_are_sorted() -> None:
    registry = ToolRegistry()
    registry.register(SearchTool({}))
    registry.register(CalculatorTool())
    assert registry.names() == ["calculator", "search"]


def test_specs_expose_schema() -> None:
    registry = ToolRegistry()
    registry.register(CalculatorTool())
    (spec,) = registry.specs()
    assert spec["name"] == "calculator"
    assert spec["input_schema"]["required"] == ["expression"]
