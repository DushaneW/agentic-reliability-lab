"""Executes a single agent against a single task and records the trajectory."""

from __future__ import annotations

import time
from dataclasses import dataclass

from arl.agents.base import ActionKind, Agent
from arl.domain.events import EventType
from arl.domain.run import Run, RunStatus, Trajectory
from arl.domain.task import Task, TaskResult
from arl.runtime.environment import VirtualFilesystem
from arl.runtime.monitor import DecisionMonitor
from arl.telemetry.recorder import TrajectoryRecorder
from arl.tools.base import ToolRegistry
from arl.tools.calculator import CalculatorTool
from arl.tools.filesystem import FilesystemTool
from arl.tools.search import SearchTool
from arl.tools.shell import ShellTool
from arl.tools.text import TextTool


@dataclass
class RunOutcome:
    run: Run
    trajectory: Trajectory
    task_result: TaskResult
    final_fs: VirtualFilesystem


def build_registry(task: Task, fs: VirtualFilesystem) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(FilesystemTool(fs))
    registry.register(CalculatorTool())
    registry.register(SearchTool(corpus=task.metadata.get("search_corpus", {})))
    registry.register(ShellTool())
    registry.register(TextTool(fs))
    return registry


def run_task(
    task: Task, agent: Agent, run: Run, monitor: DecisionMonitor | None = None
) -> RunOutcome:
    """Run `agent` against `task`, returning the full trajectory and outcome.

    `monitor`, if given, sees every decision before it executes and may
    replace it; replacements are recorded as `intervention` events.

    This is intentionally synchronous and single-threaded: the reference
    agent and tool set have no I/O latency worth parallelizing, and keeping
    the loop simple makes trajectories trivial to reason about and replay.
    """
    fs = VirtualFilesystem(initial_files=task.metadata.get("initial_files", {}))
    registry = build_registry(task, fs)
    recorder = TrajectoryRecorder(run.id)

    recorder.record(EventType.RUN_STARTED, {"kind": "run_lifecycle", "reason": task.id})

    start = time.monotonic()
    terminated_reason = "max_steps_exceeded"
    steps_taken = 0

    for step in range(task.max_steps):
        elapsed = time.monotonic() - start
        # `>=`, not `>`: monotonic() is coarse on Windows (~15 ms), so with a
        # zero budget `elapsed` can read exactly 0.0 on the first check.
        if elapsed >= task.timeout_seconds:
            terminated_reason = "timeout"
            recorder.record(EventType.RUN_FAILED, {"kind": "run_lifecycle", "reason": "timeout"})
            break

        decision = agent.decide(task.description, registry.specs(), recorder.trajectory.events)
        steps_taken = step + 1

        if monitor is not None:
            verdict = monitor(decision, recorder.trajectory.events)
            if verdict.intervened:
                recorder.record(
                    EventType.INTERVENTION,
                    {
                        "kind": "intervention",
                        "intervention_type": "stop"
                        if verdict.decision.kind == ActionKind.FINISH
                        else "override",
                        "reason": verdict.reason,
                        "triggered_by_probability": verdict.probability,
                    },
                )
                decision = verdict.decision
                if decision.kind == ActionKind.FINISH:
                    terminated_reason = "intervention_stop"
                    break

        if decision.kind == ActionKind.FINISH:
            terminated_reason = "agent_finished"
            break

        if not decision.tool_name:
            recorder.record(
                EventType.TOOL_ERROR,
                {
                    "kind": "tool_error",
                    "tool_name": "",
                    "error_type": "missing_tool_name",
                    "message": "agent requested a tool call without naming a tool",
                },
            )
            continue
        arguments = decision.arguments or {}
        recorder.record(
            EventType.TOOL_CALL,
            {"kind": "tool_call", "tool_name": decision.tool_name, "arguments": arguments},
        )
        try:
            tool = registry.get(decision.tool_name)
        except KeyError:
            recorder.record(
                EventType.TOOL_ERROR,
                {
                    "kind": "tool_error",
                    "tool_name": decision.tool_name,
                    "error_type": "unknown_tool",
                    "message": f"No such tool: {decision.tool_name}",
                },
            )
            continue

        result = tool.run(arguments)
        if result.success:
            recorder.record(
                EventType.TOOL_RESULT,
                {
                    "kind": "tool_result",
                    "tool_name": result.tool_name,
                    "success": True,
                    "result_summary": result.output,
                },
            )
        else:
            recorder.record(
                EventType.TOOL_ERROR,
                {
                    "kind": "tool_error",
                    "tool_name": result.tool_name,
                    "error_type": "tool_execution_error",
                    "message": result.error or "unknown error",
                },
            )

    wall_time = time.monotonic() - start
    status = RunStatus.SUCCEEDED if terminated_reason == "agent_finished" else RunStatus.FAILED
    if terminated_reason == "timeout":
        status = RunStatus.TIMED_OUT

    recorder.record(EventType.RUN_FINISHED, {"kind": "run_lifecycle", "reason": terminated_reason})

    run.status = status
    task_result = TaskResult(
        task_id=task.id,
        run_id=run.id,
        success=False,  # filled in by the evaluation engine, not the runner
        steps_taken=steps_taken,
        wall_time_seconds=wall_time,
        terminated_reason=terminated_reason,
        output={"files": fs.snapshot()},
    )
    return RunOutcome(run=run, trajectory=recorder.trajectory, task_result=task_result, final_fs=fs)
