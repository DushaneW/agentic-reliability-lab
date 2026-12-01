"""Hook for inspecting (and overriding) an agent's decision before it runs.

The runtime does not know about reliability models; it only knows that a
monitor may look at the proposed decision and the history so far and return
a verdict. `arl.experiments.intervention.make_monitor` builds one from a
trained model.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from arl.agents.base import AgentDecision
from arl.domain.events import TrajectoryEvent


@dataclass(frozen=True)
class MonitorVerdict:
    decision: AgentDecision
    intervened: bool = False
    reason: str = ""
    probability: float | None = None


DecisionMonitor = Callable[[AgentDecision, list[TrajectoryEvent]], MonitorVerdict]
