from __future__ import annotations

from arl.agents.base import ActionKind, AgentDecision
from arl.agents.reference import ReferenceAgent
from arl.domain.events import EventType, TrajectoryEvent
from arl.domain.run import Run
from arl.domain.task import Task
from arl.runtime.monitor import DecisionMonitor, MonitorVerdict
from arl.runtime.runner import run_task


def _stop_after(n_events: int) -> DecisionMonitor:
    def monitor(decision: AgentDecision, history: list[TrajectoryEvent]) -> MonitorVerdict:
        if len(history) >= n_events:
            return MonitorVerdict(AgentDecision(kind=ActionKind.FINISH), True, "test stop", 0.9)
        return MonitorVerdict(decision)

    return monitor


def test_monitor_can_stop_a_run(sum_task: Task) -> None:
    run = Run(task_id=sum_task.id, agent_name="reference")
    outcome = run_task(sum_task, ReferenceAgent(), run, monitor=_stop_after(3))
    assert outcome.task_result.terminated_reason == "intervention_stop"
    (event,) = outcome.trajectory.of_type(EventType.INTERVENTION)
    assert event.payload["intervention_type"] == "stop"
    assert event.payload["triggered_by_probability"] == 0.9


def test_passive_monitor_changes_nothing(sum_task: Task) -> None:
    run = Run(task_id=sum_task.id, agent_name="reference")
    outcome = run_task(sum_task, ReferenceAgent(), run, monitor=_stop_after(10_000))
    assert outcome.task_result.terminated_reason == "agent_finished"
    assert not outcome.trajectory.of_type(EventType.INTERVENTION)


def test_monitor_can_override_a_tool_call(sum_task: Task) -> None:
    def swap(decision: AgentDecision, history: list[TrajectoryEvent]) -> MonitorVerdict:
        if decision.tool_name == "calculator":
            replacement = AgentDecision(
                kind=ActionKind.TOOL_CALL, tool_name="calculator", arguments={"expression": "6"}
            )
            return MonitorVerdict(replacement, True, "pin result")
        return MonitorVerdict(decision)

    run = Run(task_id=sum_task.id, agent_name="reference")
    outcome = run_task(sum_task, ReferenceAgent(), run, monitor=swap)
    (event,) = outcome.trajectory.of_type(EventType.INTERVENTION)
    assert event.payload["intervention_type"] == "override"
    assert float(outcome.task_result.output["files"]["output.txt"]) == 6.0
