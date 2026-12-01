from __future__ import annotations

import pytest

from arl.tools.base import ToolRegistry
from arl.tools.calculator import CalculatorTool


def test_register_rejects_duplicate_names() -> None:
    registry = ToolRegistry()
    registry.register(CalculatorTool())
    with pytest.raises(ValueError, match="already registered"):
        registry.register(CalculatorTool())


def test_get_unknown_tool_raises_key_error() -> None:
    with pytest.raises(KeyError):
        ToolRegistry().get("missing")
