from __future__ import annotations

import pytest

from arl.reliability.metrics import brier_score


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
