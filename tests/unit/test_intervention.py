from __future__ import annotations

from arl.agents.base import ActionKind, AgentDecision
from arl.domain.events import EventType, TrajectoryEvent
from arl.domain.experiment import InterventionConfig
from arl.experiments.intervention import make_monitor, maybe_intervene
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


def test_high_probability_stops_tool_call() -> None:
    config = InterventionConfig(enabled=True, probability_threshold=0.6)
    outcome = maybe_intervene(TOOL, _history(3), _FixedModel(0.8), config)
    assert outcome.intervened
    assert outcome.decision.kind == ActionKind.FINISH
    assert "0.80" in outcome.decision.rationale


def test_low_probability_passes_through() -> None:
    config = InterventionConfig(enabled=True, probability_threshold=0.6)
    outcome = maybe_intervene(TOOL, _history(3), _FixedModel(0.2), config)
    assert not outcome.intervened and outcome.predicted_probability == 0.2


def test_short_history_is_not_scored() -> None:
    config = InterventionConfig(enabled=True)
    outcome = maybe_intervene(TOOL, _history(1), _FixedModel(0.99), config)
    assert not outcome.intervened and outcome.predicted_probability is None


def test_finish_is_never_overridden() -> None:
    config = InterventionConfig(enabled=True, probability_threshold=0.1)
    finish = AgentDecision(kind=ActionKind.FINISH)
    assert not maybe_intervene(finish, _history(3), _FixedModel(0.99), config).intervened


def test_make_monitor_reports_probability() -> None:
    config = InterventionConfig(enabled=True, probability_threshold=0.5)
    verdict = make_monitor(_FixedModel(0.7), config)(TOOL, _history(3))
    assert verdict.intervened and verdict.probability == 0.7
    assert verdict.reason.startswith("intervention:")
