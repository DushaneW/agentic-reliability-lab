from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from arl.agents.reference import (
    FaultProfile,
    ReferenceAgent,
    ReferencePlan,
    agent_from_task_metadata,
)
from arl.domain.run import Run
from arl.domain.task import Task, TaskResult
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


@pytest.mark.parametrize("task", load_benchmark(SUITE), ids=lambda t: t.id)
def test_graders_reject_untouched_workspace(task: Task) -> None:
    """Guards against vacuous graders that pass without any work."""
    files = dict(task.metadata.get("initial_files", {}))
    untouched = TaskResult(
        task_id=task.id,
        run_id="r",
        success=False,
        steps_taken=0,
        wall_time_seconds=0.0,
        terminated_reason="agent_finished",
        output={"files": files},
    )
    assert not evaluate(task, untouched).success


def test_generated_files_match_generator() -> None:
    spec = importlib.util.spec_from_file_location(
        "gen", Path("scripts/generate_transform_tasks.py")
    )
    assert spec is not None and spec.loader is not None
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    for task in gen.build_tasks():
        on_disk = Path(SUITE, f"{task['id']}.yaml").read_text(encoding="utf-8")
        assert on_disk == gen.render(task), task["id"]


def test_early_stop_agent_fails_transforms() -> None:
    task = load_benchmark(SUITE)[0]
    agent = ReferenceAgent(
        fault_profile=FaultProfile(premature_termination_rate=1.0),
        plan=ReferencePlan.from_metadata(task.metadata),
    )
    outcome = run_task(task, agent, Run(task_id=task.id, agent_name=agent.name))
    assert not evaluate(task, outcome.task_result).success
