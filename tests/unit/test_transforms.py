from __future__ import annotations

from arl.agents.transforms import (
    LOCAL_TRANSFORMS,
    char_count,
    count_numbers,
    format_number,
    line_count,
    lowercase,
    max_number,
    median_number,
    min_number,
    numbers_in,
    range_of_numbers,
    reverse_lines,
    sort_lines,
    sort_numbers_asc,
    sort_numbers_desc,
    unique_lines,
    uppercase,
    word_count,
)


def test_numbers_in_skips_words_and_commas() -> None:
    assert numbers_in("a 1, 2.5 b -3") == [1.0, 2.5, -3.0]


def test_format_number_drops_trailing_zero() -> None:
    assert format_number(4.0) == "4"
    assert format_number(-2.5) == "-2.5"


def test_max_and_min() -> None:
    assert max_number("3 -1 7") == "7"
    assert min_number("3 -1 7") == "-1"


def test_max_of_empty_input_is_empty() -> None:
    assert max_number("no numbers") == ""


def test_count_numbers() -> None:
    assert count_numbers("1 2 x 3") == "3"


def test_sort_numbers_both_directions() -> None:
    assert sort_numbers_asc("17 4 93") == "4,17,93"
    assert sort_numbers_desc("17 4 93") == "93,17,4"


def test_unique_lines_keeps_first_occurrence_order() -> None:
    assert unique_lines("b\na\nb\n\na") == "b\na"


def test_sort_and_reverse_lines() -> None:
    assert sort_lines("c\na\nb") == "a\nb\nc"
    assert reverse_lines("c\na\nb") == "b\na\nc"


def test_line_word_and_char_counts() -> None:
    text = "one two\n\nthree\n"
    assert line_count(text) == "2"
    assert word_count(text) == "3"
    assert char_count("  abc  ") == "3"


def test_case_transforms() -> None:
    assert uppercase("MiXed") == "MIXED"
    assert lowercase("MiXed") == "mixed"


def test_range_and_median() -> None:
    assert range_of_numbers("2 9 4") == "7"
    assert median_number("5 1 3") == "3"
    assert median_number("4 1 3 2") == "2.5"


def test_every_registered_transform_handles_empty_input() -> None:
    for name, transform in LOCAL_TRANSFORMS.items():
        assert isinstance(transform(""), str), name
