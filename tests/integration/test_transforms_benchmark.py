from __future__ import annotations

from arl.evaluation.benchmark import load_benchmark

SUITE = "benchmarks/transforms"


def test_transforms_suite_loads() -> None:
    tasks = load_benchmark(SUITE)
    assert len(tasks) >= 40
