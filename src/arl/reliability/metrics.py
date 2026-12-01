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


@dataclass(frozen=True)
class ThresholdStats:
    threshold: float
    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int

    @property
    def precision(self) -> float:
        flagged = self.true_positives + self.false_positives
        return self.true_positives / flagged if flagged else 0.0

    @property
    def recall(self) -> float:
        positives = self.true_positives + self.false_negatives
        return self.true_positives / positives if positives else 0.0

    @property
    def false_positive_rate(self) -> float:
        negatives = self.false_positives + self.true_negatives
        return self.false_positives / negatives if negatives else 0.0


def confusion_at(
    y_true: Sequence[int], y_prob: Sequence[float], threshold: float
) -> ThresholdStats:
    """Confusion counts when flagging every example with p >= threshold."""
    _check(y_true, y_prob)
    tp = fp = tn = fn = 0
    for y, p in zip(y_true, y_prob, strict=True):
        flagged = p >= threshold
        if flagged and y:
            tp += 1
        elif flagged:
            fp += 1
        elif y:
            fn += 1
        else:
            tn += 1
    return ThresholdStats(threshold, tp, fp, tn, fn)


def threshold_sweep(
    y_true: Sequence[int], y_prob: Sequence[float], thresholds: Sequence[float] | None = None
) -> list[ThresholdStats]:
    """confusion_at() for each threshold (default 0.1, 0.2, ..., 0.9)."""
    grid = thresholds if thresholds is not None else [round(0.1 * i, 1) for i in range(1, 10)]
    return [confusion_at(y_true, y_prob, t) for t in grid]


def threshold_for_recall(
    y_true: Sequence[int], y_prob: Sequence[float], target_recall: float
) -> float | None:
    """Highest threshold that still reaches `target_recall`, or None.

    Picking the highest such threshold keeps false alarms as low as possible
    for the recall you need.
    """
    _check(y_true, y_prob)
    for threshold in sorted(set(y_prob), reverse=True):
        if confusion_at(y_true, y_prob, threshold).recall >= target_recall:
            return threshold
    return None


@dataclass(frozen=True)
class EarlyWarningStats:
    """Run-level view of early warning at one threshold.

    A failing run counts as *detected* if any of its prefixes reaches the
    threshold; `mean_detection_fraction` is how far through the run (0..1)
    the first such prefix was, averaged over detected runs. A passing run
    with any prefix over the threshold is a *false alarm*.
    """

    threshold: float
    failing_runs: int
    detected_runs: int
    mean_detection_fraction: float | None
    passing_runs: int
    false_alarm_runs: int

    @property
    def detection_rate(self) -> float:
        return self.detected_runs / self.failing_runs if self.failing_runs else 0.0

    @property
    def false_alarm_rate(self) -> float:
        return self.false_alarm_runs / self.passing_runs if self.passing_runs else 0.0


def early_warning(
    run_ids: Sequence[str],
    fractions: Sequence[float],
    y_true: Sequence[int],
    y_prob: Sequence[float],
    threshold: float,
) -> EarlyWarningStats:
    """Aggregate prefix-level predictions into run-level warnings.

    The four sequences are parallel: one entry per trajectory prefix.
    `y_true` is the run's final outcome (1 = failed) repeated on each prefix.
    """
    _check(y_true, y_prob)
    if not (len(run_ids) == len(fractions) == len(y_true)):
        raise ValueError("run_ids, fractions and labels must be parallel")
    first_alarm: dict[str, float | None] = {}
    label: dict[str, int] = {}
    order = sorted(range(len(run_ids)), key=lambda i: (run_ids[i], fractions[i]))
    for i in order:
        run = run_ids[i]
        label[run] = y_true[i]
        first_alarm.setdefault(run, None)
        if first_alarm[run] is None and y_prob[i] >= threshold:
            first_alarm[run] = fractions[i]
    failing = [r for r, y in label.items() if y == 1]
    passing = [r for r, y in label.items() if y == 0]
    detected = [first_alarm[r] for r in failing if first_alarm[r] is not None]
    return EarlyWarningStats(
        threshold=threshold,
        failing_runs=len(failing),
        detected_runs=len(detected),
        mean_detection_fraction=(
            sum(f for f in detected if f is not None) / len(detected) if detected else None
        ),
        passing_runs=len(passing),
        false_alarm_runs=sum(1 for r in passing if first_alarm[r] is not None),
    )
