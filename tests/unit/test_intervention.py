from __future__ import annotations

from arl.agents.base import ActionKind, AgentDecision
from arl.domain.events import EventType, TrajectoryEvent
from arl.domain.experiment import InterventionConfig
from arl.experiments.intervention import maybe_intervene
from arl.reliability.model import ReliabilityModel


class _FixedModel(ReliabilityModel):
    def __init__(self, probability: float) -> None:
        super().__init__()
        self.is_trained = True
        self.probability = probability

    def predict_proba(self, feature_vector: list[float]) -> float:
        return self.probability


def _history(n: int) -> list[TrajectoryEvent]:
    return [
        TrajectoryEvent(run_id="r", step_index=i, event_type=EventType.RUN_STARTED, payload={})
        for i in range(n)
    ]


TOOL = AgentDecision(kind=ActionKind.TOOL_CALL, tool_name="calculator", arguments={})


def test_disabled_config_never_intervenes() -> None:
    outcome = maybe_intervene(TOOL, _history(5), _FixedModel(0.99), InterventionConfig())
    assert not outcome.intervened
