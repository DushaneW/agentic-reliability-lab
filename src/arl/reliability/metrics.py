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


def brier_score(y_true: Sequence[int], y_prob: Sequence[float]) -> float:
    """Mean squared error between predicted probability and the 0/1 outcome."""
    _check(y_true, y_prob)
    return sum((p - y) ** 2 for y, p in zip(y_true, y_prob, strict=True)) / len(y_true)
