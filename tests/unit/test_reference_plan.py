from __future__ import annotations

import pytest

from arl.agents.reference import ReferencePlan


def test_default_plan_is_sum_over_input_txt() -> None:
    plan = ReferencePlan()
    assert (plan.op, plan.input_path, plan.output_path) == ("sum", "input.txt", "output.txt")


def test_unknown_op_is_rejected() -> None:
    with pytest.raises(ValueError, match="unsupported"):
        ReferencePlan(op="divine")


def test_plan_from_metadata() -> None:
    plan = ReferencePlan.from_metadata({"reference_plan": {"op": "max", "input": "d.txt"}})
    assert plan.op == "max" and plan.input_path == "d.txt" and plan.output_path == "output.txt"
    assert not plan.uses_calculator
