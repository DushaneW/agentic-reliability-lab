from __future__ import annotations

from arl.agents.base import ActionKind, AgentDecision
from arl.agents.reference import ReferenceAgent
from arl.domain.events import EventType
from arl.domain.run import Run
from arl.domain.task import Task
from arl.runtime.runner import run_task


def _scripted(decision: AgentDecision) -> ReferenceAgent:
    return ReferenceAgent(scripted_steps={0: decision})


def test_missing_tool_name_is_recorded_as_tool_error(sum_task: Task) -> None:
    agent = _scripted(AgentDecision(kind=ActionKind.TOOL_CALL))
    outcome = run_task(sum_task, agent, Run(task_id=sum_task.id, agent_name="reference"))
    errors = outcome.trajectory.of_type(EventType.TOOL_ERROR)
    assert errors[0].payload["error_type"] == "missing_tool_name"


def test_unknown_tool_is_recorded_as_tool_error(sum_task: Task) -> None:
    agent = _scripted(AgentDecision(kind=ActionKind.TOOL_CALL, tool_name="teleport"))
    outcome = run_task(sum_task, agent, Run(task_id=sum_task.id, agent_name="reference"))
    errors = outcome.trajectory.of_type(EventType.TOOL_ERROR)
    assert errors[0].payload["error_type"] == "unknown_tool"


def test_run_still_completes_after_bad_first_step(sum_task: Task) -> None:
    agent = _scripted(AgentDecision(kind=ActionKind.TOOL_CALL, tool_name="teleport"))
    outcome = run_task(sum_task, agent, Run(task_id=sum_task.id, agent_name="reference"))
    assert outcome.task_result.terminated_reason == "agent_finished"


def test_max_steps_exceeded(sum_task: Task) -> None:
    task = sum_task.model_copy(update={"max_steps": 2})
    outcome = run_task(task, ReferenceAgent(), Run(task_id=task.id, agent_name="reference"))
    assert outcome.task_result.terminated_reason == "max_steps_exceeded"
    assert outcome.task_result.steps_taken == 2


def test_final_files_include_initial_files(sum_task: Task) -> None:
    outcome = run_task(sum_task, ReferenceAgent(), Run(task_id=sum_task.id, agent_name="reference"))
    assert outcome.task_result.output["files"]["input.txt"] == "1 2 3"


def test_text_tool_is_available(sum_task: Task) -> None:
    decision = AgentDecision(
        kind=ActionKind.TOOL_CALL,
        tool_name="text",
        arguments={"op": "count", "path": "input.txt", "pattern": "1"},
    )
    outcome = run_task(
        sum_task, _scripted(decision), Run(task_id=sum_task.id, agent_name="reference")
    )
    first_result = outcome.trajectory.of_type(EventType.TOOL_RESULT)[0]
    assert first_result.payload["tool_name"] == "text"
    assert first_result.payload["result_summary"] == "1"
