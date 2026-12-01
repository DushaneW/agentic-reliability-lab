"""Reference agent: a deterministic, scripted policy (no LLM).

It exists to exercise the runtime end to end and to produce labelled
trajectories for the reliability model. Two knobs control its behaviour:

- `FaultProfile`: per-decision probabilities of specific mistakes (wrong
  tool, repeating an action, ignoring an error, stopping early). Rates are
  population-level and drive the reliability dataset.
- `scripted_steps`: forces an exact decision at a given `decide()` call
  index. Used by `benchmarks/failures` to build trajectories that trigger
  one detector in isolation.

The failure shapes are simulated, not learned from real LLM agents; see
docs/research/limitations.md.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from arl.agents.base import ActionKind, Agent, AgentDecision
from arl.agents.transforms import LOCAL_TRANSFORMS
from arl.domain.events import EventType, TrajectoryEvent
from arl.domain.task import Task


@dataclass(frozen=True)
class FaultProfile:
    """Probabilities (per decision) that the agent behaves incompetently."""

    wrong_tool_rate: float = 0.0
    repeat_action_rate: float = 0.0
    ignore_error_rate: float = 0.0
    premature_termination_rate: float = 0.0

    @property
    def is_clean(self) -> bool:
        return (
            self.wrong_tool_rate == 0
            and self.repeat_action_rate == 0
            and self.ignore_error_rate == 0
            and self.premature_termination_rate == 0
        )


CALCULATOR_OPS = ("sum", "product", "mean")
SUPPORTED_OPS = (*CALCULATOR_OPS, *sorted(LOCAL_TRANSFORMS))


@dataclass(frozen=True)
class ReferencePlan:
    """What the agent does with the task input.

    Calculator ops (`sum`, `product`, `mean`) build an expression and call
    the calculator tool before writing. Every other op is a local transform
    from `arl.agents.transforms`, written directly to the output file.
    """

    op: str = "sum"
    input_path: str = "input.txt"
    output_path: str = "output.txt"

    def __post_init__(self) -> None:
        if self.op not in SUPPORTED_OPS:
            raise ValueError(f"unsupported reference op {self.op!r}")

    @property
    def uses_calculator(self) -> bool:
        return self.op in CALCULATOR_OPS

    @classmethod
    def from_metadata(cls, metadata: dict[str, Any]) -> ReferencePlan:
        raw = metadata.get("reference_plan") or {}
        return cls(
            op=raw.get("op", "sum"),
            input_path=raw.get("input", "input.txt"),
            output_path=raw.get("output", "output.txt"),
        )


class ReferenceAgent(Agent):
    """Generic read -> transform -> write agent for the smoke/coding benchmarks."""

    name = "reference"

    def __init__(
        self,
        fault_profile: FaultProfile | None = None,
        seed: int = 0,
        scripted_steps: dict[int, AgentDecision] | None = None,
        plan: ReferencePlan | None = None,
    ) -> None:
        self.fault_profile = fault_profile or FaultProfile()
        self.plan = plan or ReferencePlan()
        self._rng = random.Random(seed)
        self._last_decision: AgentDecision | None = None
        self.scripted_steps = scripted_steps or {}
        self._call_index = 0

    def decide(
        self,
        task_description: str,
        tool_specs: list[dict[str, Any]],
        history: list[TrajectoryEvent],
    ) -> AgentDecision:
        del task_description, tool_specs  # strategy is driven by op/metadata seen in history

        call_index = self._call_index
        self._call_index += 1
        if call_index in self.scripted_steps:
            # Forced decision for this exact call, bypassing FaultProfile
            # entirely — see the module docstring for why this exists
            # alongside the probabilistic fault mechanism.
            decision = self.scripted_steps[call_index]
            self._last_decision = decision
            return decision

        step = self._plan_step(history)

        if self._rng.random() < self.fault_profile.premature_termination_rate:
            return AgentDecision(kind=ActionKind.FINISH, rationale="fault: stopped early")

        if step is None:
            return AgentDecision(kind=ActionKind.FINISH, rationale="plan complete")

        decision = step
        if self._rng.random() < self.fault_profile.wrong_tool_rate:
            decision = AgentDecision(
                kind=ActionKind.TOOL_CALL,
                tool_name="calculator",
                arguments={"expression": "1/0"},
                rationale="fault: wrong tool selected",
            )

        last_result_failed = self._last_result_failed(history)
        if last_result_failed and self._rng.random() < self.fault_profile.ignore_error_rate:
            # Repeat the exact same failing action instead of adapting.
            decision = self._last_decision or decision
        elif self._rng.random() < self.fault_profile.repeat_action_rate and self._last_decision:
            decision = self._last_decision

        self._last_decision = decision
        return decision

    def _last_result_failed(self, history: list[TrajectoryEvent]) -> bool:
        for event in reversed(history):
            if event.event_type == EventType.TOOL_RESULT:
                return not bool(event.payload.get("success", True))
            if event.event_type == EventType.TOOL_ERROR:
                return True
        return False

    def _plan_step(self, history: list[TrajectoryEvent]) -> AgentDecision | None:
        """Generic three-phase plan: list -> read+op -> write, then finish."""
        tool_calls = [e for e in history if e.event_type == EventType.TOOL_CALL]
        n = len(tool_calls)

        if n == 0:
            return AgentDecision(
                kind=ActionKind.TOOL_CALL,
                tool_name="filesystem",
                arguments={"op": "list"},
                rationale="inspect available files",
            )
        if n == 1:
            return AgentDecision(
                kind=ActionKind.TOOL_CALL,
                tool_name="filesystem",
                arguments={"op": "read", "path": self.plan.input_path},
                rationale="read task input",
            )
        if n == 2:
            input_content = self._find_last_read(history)
            if not self.plan.uses_calculator:
                return AgentDecision(
                    kind=ActionKind.TOOL_CALL,
                    tool_name="filesystem",
                    arguments={
                        "op": "write",
                        "path": self.plan.output_path,
                        "content": LOCAL_TRANSFORMS[self.plan.op](input_content),
                    },
                    rationale=f"write {self.plan.op} of input",
                )
            expression = self._build_expression(input_content, self.plan.op)
            return AgentDecision(
                kind=ActionKind.TOOL_CALL,
                tool_name="calculator",
                arguments={"expression": expression},
                rationale="compute result",
            )
        if n == 3 and self.plan.uses_calculator:
            result_value = self._find_last_calculator_result(history)
            return AgentDecision(
                kind=ActionKind.TOOL_CALL,
                tool_name="filesystem",
                arguments={
                    "op": "write",
                    "path": self.plan.output_path,
                    "content": result_value,
                },
                rationale="write result",
            )
        return None

    @staticmethod
    def _find_last_read(history: list[TrajectoryEvent]) -> str:
        for event in reversed(history):
            if event.event_type == EventType.TOOL_RESULT and event.payload.get(
                "tool_name"
            ) == "filesystem":
                return str(event.payload.get("result_summary", ""))
        return ""

    @staticmethod
    def _build_expression(content: str, op: str = "sum") -> str:
        numbers = [tok for tok in content.replace(",", " ").split() if _is_number(tok)]
        if not numbers:
            return "0"
        if op == "product":
            return "*".join(f"({n})" for n in numbers)
        if op == "mean":
            return f"({'+'.join(numbers)})/{len(numbers)}"
        return "+".join(numbers)

    @staticmethod
    def _find_last_calculator_result(history: list[TrajectoryEvent]) -> str:
        for event in reversed(history):
            if event.event_type == EventType.TOOL_RESULT and event.payload.get(
                "tool_name"
            ) == "calculator":
                return str(event.payload.get("result_summary", ""))
        return "0"


def _is_number(token: str) -> bool:
    try:
        float(token)
    except ValueError:
        return False
    return True


def agent_from_task_metadata(task: Task, seed: int) -> ReferenceAgent:
    """Builds a ReferenceAgent configured from a task's own metadata.

    Benchmark tasks may declare, under `metadata`:

    - `fault_profile`: kwargs for `FaultProfile` (e.g.
      `{"repeat_action_rate": 1.0}`), applied for the whole run.
    - `reference_plan`: `{op, input, output}`; see `ReferencePlan`.
    - `scripted_steps`: a mapping of `decide()` call index -> forced
      tool call, e.g.
      `{0: {"tool_name": "filesystem", "arguments": {"op": "bogus"}}}`.
      Each entry may set `kind: finish` instead of a tool call.

    This lets a benchmark suite (see `benchmarks/failures` and
    `docs/benchmarks.md`) declare a deterministic failure scenario
    entirely in the task YAML, the same way it already declares
    `initial_files`. Tasks that set neither key (every task in every
    benchmark suite that existed before `benchmarks/failures`) get back
    exactly the plain `ReferenceAgent(seed=seed)` they got before this
    function existed — this is an additive read of `task.metadata`, not a
    change to how any existing task is interpreted.
    """
    fault_profile_kwargs = task.metadata.get("fault_profile") or {}
    fault_profile = FaultProfile(**fault_profile_kwargs) if fault_profile_kwargs else None

    scripted_steps_raw = task.metadata.get("scripted_steps") or {}
    scripted_steps: dict[int, AgentDecision] = {}
    for index, step in scripted_steps_raw.items():
        kind = ActionKind.FINISH if step.get("kind") == "finish" else ActionKind.TOOL_CALL
        scripted_steps[int(index)] = AgentDecision(
            kind=kind,
            tool_name=step.get("tool_name"),
            arguments=step.get("arguments"),
            rationale=step.get("rationale", "scripted"),
        )

    return ReferenceAgent(
        fault_profile=fault_profile,
        seed=seed,
        scripted_steps=scripted_steps or None,
        plan=ReferencePlan.from_metadata(task.metadata),
    )
