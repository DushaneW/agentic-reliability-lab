"""Metrics for probability forecasts of run failure.

AUROC says whether failing runs are ranked above passing ones; it says
nothing about whether a predicted 0.8 means "fails 80% of the time", and
nothing about *when* during a run the warning arrives. The functions here
cover those two gaps: calibration (Brier score, expected calibration error)
and run-level early warning (how early, how often, how many false alarms).

Inputs are plain sequences so the functions work on any model's output.
"""

from __future__ import annotations

from collections.abc import Sequence


def _check(y_true: Sequence[int], y_prob: Sequence[float]) -> None:
    if len(y_true) != len(y_prob):
        raise ValueError("y_true and y_prob must have the same length")
    if not y_true:
        raise ValueError("need at least one example")
