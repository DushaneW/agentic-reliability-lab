from __future__ import annotations

import pytest

from arl.reliability.metrics import (
    brier_score,
    calibration_bins,
    confusion_at,
    early_warning,
    expected_calibration_error,
    threshold_for_recall,
    threshold_sweep,
)


def test_brier_perfect_and_worst() -> None:
    assert brier_score([0, 1], [0.0, 1.0]) == 0.0
    assert brier_score([0, 1], [1.0, 0.0]) == 1.0


def test_brier_constant_half() -> None:
    assert brier_score([0, 1, 1, 0], [0.5] * 4) == 0.25


def test_metrics_reject_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="same length"):
        brier_score([0, 1], [0.5])
    with pytest.raises(ValueError, match="at least one"):
        brier_score([], [])


def test_calibration_bins_skip_empty_bins() -> None:
    bins = calibration_bins([0, 1, 1], [0.05, 0.95, 1.0], n_bins=10)
    assert [b.count for b in bins] == [1, 2]
    assert bins[-1].observed_rate == 1.0


def test_calibration_bins_reject_zero_bins() -> None:
    with pytest.raises(ValueError):
        calibration_bins([0], [0.1], n_bins=0)


def test_ece_is_zero_for_calibrated_forecast() -> None:
    y = [1, 0, 1, 0]
    assert expected_calibration_error(y, [0.5] * 4, n_bins=2) == 0.0


def test_ece_for_overconfident_forecast() -> None:
    assert expected_calibration_error([0, 0], [0.9, 0.9], n_bins=10) == pytest.approx(0.9)


def test_confusion_at_threshold() -> None:
    stats = confusion_at([1, 1, 0, 0], [0.9, 0.2, 0.7, 0.1], threshold=0.5)
    assert (stats.true_positives, stats.false_negatives) == (1, 1)
    assert (stats.false_positives, stats.true_negatives) == (1, 1)
    assert stats.precision == 0.5 and stats.recall == 0.5 and stats.false_positive_rate == 0.5


def test_confusion_rates_without_positives() -> None:
    stats = confusion_at([0, 0], [0.1, 0.2], threshold=0.5)
    assert stats.precision == 0.0 and stats.recall == 0.0


def test_threshold_sweep_recall_is_monotone() -> None:
    sweep = threshold_sweep([1, 1, 0, 1], [0.15, 0.55, 0.4, 0.95])
    recalls = [s.recall for s in sweep]
    assert recalls == sorted(recalls, reverse=True)
    assert len(sweep) == 9


def test_threshold_for_recall() -> None:
    y = [1, 1, 0, 0]
    p = [0.9, 0.6, 0.7, 0.1]
    assert threshold_for_recall(y, p, 0.5) == 0.9
    assert threshold_for_recall(y, p, 1.0) == 0.6
    assert threshold_for_recall([0, 0], [0.1, 0.2], 1.0) is None


def test_early_warning_detection_and_false_alarms() -> None:
    runs = ["a", "a", "b", "b", "c", "c"]
    fractions = [0.2, 0.6, 0.2, 0.6, 0.2, 0.6]
    labels = [1, 1, 1, 1, 0, 0]
    probs = [0.3, 0.8, 0.9, 0.9, 0.1, 0.7]
    stats = early_warning(runs, fractions, labels, probs, threshold=0.5)
    assert stats.detected_runs == 2 and stats.failing_runs == 2
    assert stats.mean_detection_fraction == pytest.approx(0.4)
    assert stats.false_alarm_runs == 1 and stats.false_alarm_rate == 1.0


def test_early_warning_ignores_input_order() -> None:
    a = early_warning(["r", "r"], [0.6, 0.2], [1, 1], [0.9, 0.9], 0.5)
    assert a.mean_detection_fraction == 0.2


def test_early_warning_no_detection() -> None:
    stats = early_warning(["r"], [1.0], [1], [0.1], 0.5)
    assert stats.detection_rate == 0.0 and stats.mean_detection_fraction is None
