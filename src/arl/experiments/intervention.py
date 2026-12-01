"""Intervention strategies triggered by the reliability model during a run.

An intervention fires when predicted failure probability crosses a
threshold. The only strategy implemented is stop-on-predicted-failure: if the
model's probability for the run so far is at or above the threshold and the
agent proposes another tool call, the proposal is replaced by a `finish`. It
saves the remaining steps of a run that is probably doomed; it does not
recover the run. See docs/research/limitations.md for what a "critic" or
"re-plan" intervention would require that this system does not yet have (a
second model call).
"""

from __future__ import annotations

from dataclasses import dataclass

from arl.agents.base import ActionKind, AgentDecision
from arl.domain.events import TrajectoryEvent
from arl.domain.experiment import InterventionConfig
from arl.reliability.features import extract_features
from arl.reliability.model import ReliabilityModel
from arl.runtime.monitor import DecisionMonitor, MonitorVerdict


@dataclass
class InterventionOutcome:
    decision: AgentDecision
    intervened: bool
    predicted_probability: float | None = None


def maybe_intervene(
    proposed: AgentDecision,
    history_events: list[TrajectoryEvent],
    model: ReliabilityModel,
    config: InterventionConfig,
) -> InterventionOutcome:
    if not config.enabled or not model.is_trained or len(history_events) < 2:
        return InterventionOutcome(decision=proposed, intervened=False)

    features = extract_features(history_events)
    probability = model.predict_proba(features.as_list())

    if probability < config.probability_threshold:
        return InterventionOutcome(
            decision=proposed, intervened=False, predicted_probability=probability
        )

    if proposed.kind == ActionKind.TOOL_CALL:
        forced = AgentDecision(
            kind=ActionKind.FINISH,
            rationale=f"intervention: predicted failure probability {probability:.2f}",
        )
        return InterventionOutcome(
            decision=forced, intervened=True, predicted_probability=probability
        )

    return InterventionOutcome(
        decision=proposed, intervened=False, predicted_probability=probability
    )


def make_monitor(model: ReliabilityModel, config: InterventionConfig) -> DecisionMonitor:
    """Adapt maybe_intervene() to the runtime's DecisionMonitor hook."""

    def monitor(decision: AgentDecision, history: list[TrajectoryEvent]) -> MonitorVerdict:
        outcome = maybe_intervene(decision, history, model, config)
        return MonitorVerdict(
            decision=outcome.decision,
            intervened=outcome.intervened,
            reason=outcome.decision.rationale if outcome.intervened else "",
            probability=outcome.predicted_probability,
        )

    return monitor
