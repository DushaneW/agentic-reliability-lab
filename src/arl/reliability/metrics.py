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
from dataclasses import dataclass


def _check(y_true: Sequence[int], y_prob: Sequence[float]) -> None:
    if len(y_true) != len(y_prob):
        raise ValueError("y_true and y_prob must have the same length")
    if not y_true:
        raise ValueError("need at least one example")


def brier_score(y_true: Sequence[int], y_prob: Sequence[float]) -> float:
    """Mean squared error between predicted probability and the 0/1 outcome."""
    _check(y_true, y_prob)
    return sum((p - y) ** 2 for y, p in zip(y_true, y_prob, strict=True)) / len(y_true)


@dataclass(frozen=True)
class CalibrationBin:
    lower: float
    upper: float
    count: int
    mean_predicted: float
    observed_rate: float


def calibration_bins(
    y_true: Sequence[int], y_prob: Sequence[float], n_bins: int = 10
) -> list[CalibrationBin]:
    """Equal-width probability bins; empty bins are omitted.

    The last bin is closed on the right so a probability of exactly 1.0 is
    counted.
    """
    _check(y_true, y_prob)
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    buckets: list[list[tuple[int, float]]] = [[] for _ in range(n_bins)]
    for y, p in zip(y_true, y_prob, strict=True):
        index = min(int(p * n_bins), n_bins - 1)
        buckets[index].append((y, p))
    bins: list[CalibrationBin] = []
    for i, bucket in enumerate(buckets):
        if not bucket:
            continue
        bins.append(
            CalibrationBin(
                lower=i / n_bins,
                upper=(i + 1) / n_bins,
                count=len(bucket),
                mean_predicted=sum(p for _, p in bucket) / len(bucket),
                observed_rate=sum(y for y, _ in bucket) / len(bucket),
            )
        )
    return bins


def expected_calibration_error(
    y_true: Sequence[int], y_prob: Sequence[float], n_bins: int = 10
) -> float:
    """Count-weighted mean gap between predicted and observed failure rate."""
    bins = calibration_bins(y_true, y_prob, n_bins)
    total = sum(b.count for b in bins)
    return sum(b.count * abs(b.mean_predicted - b.observed_rate) for b in bins) / total
