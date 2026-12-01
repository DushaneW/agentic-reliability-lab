from __future__ import annotations

from arl.agents.transforms import numbers_in


def test_numbers_in_skips_words_and_commas() -> None:
    assert numbers_in("a 1, 2.5 b -3") == [1.0, 2.5, -3.0]
