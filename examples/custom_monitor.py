"""Attach a custom monitor to a run.

The monitor below stops the agent once three tool calls have failed. It
shows the hook that `arl experiment run` uses for model-driven
interventions, without needing a trained model.

Run: python examples/custom_monitor.py
"""

from __future__ import annotations

from arl.agents.base import ActionKind, AgentDecision
from arl.agents.reference import FaultProfile, ReferenceAgent
from arl.domain.events import EventType, TrajectoryEvent
from arl.domain.run import Run
from arl.evaluation.benchmark import load_benchmark
from arl.runtime.monitor import MonitorVerdict
from arl.runtime.runner import run_task


def stop_after_three_errors(
    decision: AgentDecision, history: list[TrajectoryEvent]
) -> MonitorVerdict:
    errors = sum(1 for e in history if e.event_type == EventType.TOOL_ERROR)
    if errors >= 3 and decision.kind == ActionKind.TOOL_CALL:
        return MonitorVerdict(
            AgentDecision(kind=ActionKind.FINISH), intervened=True, reason="3 tool errors"
        )
    return MonitorVerdict(decision)


def main() -> None:
    task = load_benchmark("benchmarks/coding")[0]
    agent = ReferenceAgent(fault_profile=FaultProfile(wrong_tool_rate=0.8), seed=3)
    run = Run(task_id=task.id, agent_name=agent.name)
    outcome = run_task(task, agent, run, monitor=stop_after_three_errors)
    print(f"terminated: {outcome.task_result.terminated_reason}")
    print(f"steps: {outcome.task_result.steps_taken}")


if __name__ == "__main__":
    main()
