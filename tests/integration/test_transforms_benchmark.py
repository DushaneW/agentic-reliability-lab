from __future__ import annotations

import pytest

from arl.agents.reference import agent_from_task_metadata
from arl.domain.run import Run
from arl.domain.task import Task
from arl.evaluation.benchmark import load_benchmark
from arl.evaluation.engine import evaluate
from arl.runtime.runner import run_task

SUITE = "benchmarks/transforms"


def test_transforms_suite_loads() -> None:
    tasks = load_benchmark(SUITE)
    assert len(tasks) >= 40


@pytest.mark.parametrize("task", load_benchmark(SUITE), ids=lambda t: t.id)
def test_clean_reference_agent_solves_every_task(task: Task) -> None:
    agent = agent_from_task_metadata(task, seed=0)
    outcome = run_task(task, agent, Run(task_id=task.id, agent_name=agent.name))
    evaluation = evaluate(task, outcome.task_result)
    assert evaluation.success, evaluation.details
