from __future__ import annotations

from arl.agents.reference import ReferencePlan


def test_default_plan_is_sum_over_input_txt() -> None:
    plan = ReferencePlan()
    assert (plan.op, plan.input_path, plan.output_path) == ("sum", "input.txt", "output.txt")
