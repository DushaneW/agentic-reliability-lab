"""Pure text transforms the reference agent can apply to a task's input.

Each transform takes the full text of the input file and returns the exact
text to write to the output file. They are deliberately simple and
deterministic: the point is to give benchmark tasks more than one shape
(sum, sort, dedupe, ...) without making the agent "smart".
"""

from __future__ import annotations

from collections.abc import Callable


def numbers_in(text: str) -> list[float]:
    """Every whitespace- or comma-separated token that parses as a number."""
    values: list[float] = []
    for token in text.replace(",", " ").split():
        try:
            values.append(float(token))
        except ValueError:
            continue
    return values


def format_number(value: float) -> str:
    """Integers without a trailing .0, everything else via repr()."""
    if value.is_integer():
        return str(int(value))
    return repr(value)


def max_number(text: str) -> str:
    values = numbers_in(text)
    return format_number(max(values)) if values else ""


def min_number(text: str) -> str:
    values = numbers_in(text)
    return format_number(min(values)) if values else ""


def count_numbers(text: str) -> str:
    return str(len(numbers_in(text)))


def sort_numbers_asc(text: str) -> str:
    return ",".join(format_number(v) for v in sorted(numbers_in(text)))


def sort_numbers_desc(text: str) -> str:
    return ",".join(format_number(v) for v in sorted(numbers_in(text), reverse=True))


def _lines(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip()]


def unique_lines(text: str) -> str:
    """Non-empty lines, first occurrence kept, original order preserved."""
    return "\n".join(dict.fromkeys(_lines(text)))


def sort_lines(text: str) -> str:
    return "\n".join(sorted(_lines(text)))


def reverse_lines(text: str) -> str:
    return "\n".join(reversed(_lines(text)))


def line_count(text: str) -> str:
    return str(len(_lines(text)))


def word_count(text: str) -> str:
    return str(len(text.split()))


def uppercase(text: str) -> str:
    return text.upper()


def lowercase(text: str) -> str:
    return text.lower()


def char_count(text: str) -> str:
    """Characters excluding surrounding whitespace."""
    return str(len(text.strip()))


def range_of_numbers(text: str) -> str:
    """max - min, the spread of the numbers in the input."""
    values = numbers_in(text)
    return format_number(max(values) - min(values)) if values else ""


def median_number(text: str) -> str:
    values = sorted(numbers_in(text))
    if not values:
        return ""
    mid = len(values) // 2
    if len(values) % 2:
        return format_number(values[mid])
    return format_number((values[mid - 1] + values[mid]) / 2)


LOCAL_TRANSFORMS: dict[str, Callable[[str], str]] = {
    "max": max_number,
    "min": min_number,
    "count": count_numbers,
    "range": range_of_numbers,
    "median": median_number,
    "sort_asc": sort_numbers_asc,
    "sort_desc": sort_numbers_desc,
    "unique_lines": unique_lines,
    "sort_lines": sort_lines,
    "reverse_lines": reverse_lines,
    "line_count": line_count,
    "word_count": word_count,
    "char_count": char_count,
    "uppercase": uppercase,
    "lowercase": lowercase,
}
"""Ops the agent computes itself and writes directly (no calculator call)."""
