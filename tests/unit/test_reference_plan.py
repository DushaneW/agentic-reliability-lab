from __future__ import annotations

import pytest

from arl.agents.reference import ReferenceAgent, ReferencePlan, agent_from_task_metadata
from arl.domain.events import EventType
from arl.domain.run import Run
from arl.domain.task import Task
from arl.runtime.runner import run_task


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


def _final_output(task: Task, op: str, content: str) -> str:
    plan = ReferencePlan(op=op)
    task = task.model_copy(update={"metadata": {"initial_files": {"input.txt": content}}})
    outcome = run_task(
        task, ReferenceAgent(plan=plan), Run(task_id=task.id, agent_name="reference")
    )
    return str(outcome.task_result.output["files"].get("output.txt", ""))


def test_agent_runs_sum_plan(sum_task: Task) -> None:
    assert float(_final_output(sum_task, "sum", "1 2 3")) == 6.0


def test_agent_runs_product_plan(sum_task: Task) -> None:
    assert float(_final_output(sum_task, "product", "2 -3 4")) == -24.0


def test_agent_runs_mean_plan(sum_task: Task) -> None:
    assert float(_final_output(sum_task, "mean", "2 4 9")) == 5.0


def test_agent_runs_max_plan(sum_task: Task) -> None:
    assert _final_output(sum_task, "max", "3 9 1") == "9"


def test_agent_runs_sort_asc_plan(sum_task: Task) -> None:
    assert _final_output(sum_task, "sort_asc", "3 9 1") == "1,3,9"


def test_agent_runs_unique_lines_plan(sum_task: Task) -> None:
    assert _final_output(sum_task, "unique_lines", "a\nb\na") == "a\nb"


def test_local_plan_uses_three_tool_calls(sum_task: Task) -> None:
    task = sum_task.model_copy(update={"metadata": {"initial_files": {"input.txt": "1 2"}}})
    agent = ReferenceAgent(plan=ReferencePlan(op="max"))
    outcome = run_task(task, agent, Run(task_id=task.id, agent_name="reference"))
    calls = outcome.trajectory.of_type(EventType.TOOL_CALL)
    assert [c.payload["tool_name"] for c in calls] == ["filesystem"] * 3


def test_agent_from_metadata_reads_plan(sum_task: Task) -> None:
    task = sum_task.model_copy(
        update={"metadata": {"initial_files": {}, "reference_plan": {"op": "min"}}}
    )
    assert agent_from_task_metadata(task, seed=0).plan.op == "min"
