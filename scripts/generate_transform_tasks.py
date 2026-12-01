"""Generates benchmarks/transforms/*.yaml.

Each task names a `reference_plan` op (see arl.agents.reference.ReferencePlan)
so the scripted reference agent can solve it, which lets the reliability
dataset include more than one task shape. Expected outputs are computed here
with the standard library, independently of arl.agents.transforms, so a bug
in a transform shows up as a failing task instead of being baked into the
expected value.

Run: python scripts/generate_transform_tasks.py
"""

from __future__ import annotations

import math
import random
import statistics
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
SUITE = ROOT / "benchmarks" / "transforms"

WORDS = [
    "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel",
    "india", "juliet", "kilo", "lima", "mike", "november", "oscar", "papa",
]  # fmt: skip
LOG_LEVELS = ["INFO", "WARN", "ERROR", "DEBUG"]


def _fmt(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else repr(float(value))


def _numeric(expected: float, path: str) -> dict[str, Any]:
    return {
        "kind": "numeric_file_equals",
        "config": {"path": path, "expected": float(expected), "tolerance": 1e-6},
    }


def _exact(expected: str, path: str) -> dict[str, Any]:
    return {"kind": "file_equals", "config": {"path": path, "expected": expected}}


def _lines(expected: list[str], path: str) -> dict[str, Any]:
    return {"kind": "lines_equal", "config": {"path": path, "expected": expected}}


def _task(
    task_id: str,
    description: str,
    op: str,
    content: str,
    grader: dict[str, Any],
    difficulty: str,
    input_path: str = "input.txt",
    output_path: str = "output.txt",
    max_steps: int = 8,
) -> dict[str, Any]:
    return {
        "id": task_id,
        "description": description,
        "category": "tool_use",
        "difficulty": difficulty,
        "environment": "sandboxed_fs",
        "grader": grader,
        "timeout_seconds": 10.0,
        "max_steps": max_steps,
        "metadata": {
            "initial_files": {input_path: content},
            "reference_plan": {"op": op, "input": input_path, "output": output_path},
        },
    }


NUMERIC_OPS: dict[str, tuple[str, Any]] = {
    "sum": ("the sum of", math.fsum),
    "product": ("the product of", math.prod),
    "mean": ("the arithmetic mean of", statistics.fmean),
    "max": ("the largest of", max),
    "min": ("the smallest of", min),
    "count": ("how many numbers are in", len),
    "range": ("the difference between the largest and smallest of", lambda v: max(v) - min(v)),
    "median": ("the median of", statistics.median),
}


def numeric_tasks(rng: random.Random) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    paths = [
        ("input.txt", "output.txt"),
        ("data/readings.txt", "result.txt"),
        ("scores.csv", "answer.txt"),
    ]
    for op, (phrase, fn) in NUMERIC_OPS.items():
        for variant, (input_path, output_path) in enumerate(paths, start=1):
            size = 3 + 2 * variant
            if op == "product":
                values = [rng.randint(-5, 9) or 1 for _ in range(size)]
            else:
                values = [rng.randint(-200, 200) for _ in range(size)]
            separator = ", " if input_path.endswith(".csv") else " "
            content = separator.join(str(v) for v in values)
            difficulty = ["easy", "medium", "hard"][variant - 1]
            tasks.append(
                _task(
                    f"transforms-{op}-{variant:02d}",
                    f"{input_path} contains numbers. Write {phrase} them to {output_path}.",
                    op,
                    content,
                    _numeric(fn(values), output_path),
                    difficulty,
                    input_path,
                    output_path,
                )
            )
    return tasks


def sort_tasks(rng: random.Random) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for op, reverse, word in (("sort_asc", False, "ascending"), ("sort_desc", True, "descending")):
        for variant in (1, 2, 3):
            values = rng.sample(range(-50, 100), 4 + variant * 2)
            expected = ",".join(_fmt(v) for v in sorted(values, reverse=reverse))
            tasks.append(
                _task(
                    f"transforms-{op}-{variant:02d}",
                    f"input.txt contains integers. Write them to output.txt in {word} order, "
                    "comma-separated with no spaces.",
                    op,
                    " ".join(str(v) for v in values),
                    _exact(expected, "output.txt"),
                    "medium",
                )
            )
    return tasks


def line_tasks(rng: random.Random) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for variant in (1, 2, 3):
        words = [rng.choice(WORDS[: 4 + variant * 3]) for _ in range(6 + variant * 3)]
        content = "\n".join(words) + "\n"
        unique = list(dict.fromkeys(words))
        tasks.append(
            _task(
                f"transforms-unique_lines-{variant:02d}",
                "names.txt lists one name per line, with repeats. Write each name once, "
                "in order of first appearance, to unique.txt.",
                "unique_lines",
                content,
                _lines(unique, "unique.txt"),
                "medium",
                "names.txt",
                "unique.txt",
            )
        )
        tasks.append(
            _task(
                f"transforms-sort_lines-{variant:02d}",
                "names.txt lists one name per line. Write the names sorted alphabetically "
                "to sorted.txt.",
                "sort_lines",
                content,
                _lines(sorted(words), "sorted.txt"),
                "easy",
                "names.txt",
                "sorted.txt",
            )
        )
        lines = [f"{rng.choice(LOG_LEVELS)} event {i}" for i in range(4 + variant)]
        tasks.append(
            _task(
                f"transforms-reverse_lines-{variant:02d}",
                "app.log is in chronological order. Write its lines newest-first to reversed.log.",
                "reverse_lines",
                "\n".join(lines) + "\n",
                _lines(lines[::-1], "reversed.log"),
                "easy",
                "app.log",
                "reversed.log",
            )
        )
    return tasks


def count_tasks(rng: random.Random) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for variant in (1, 2, 3):
        lines = [
            " ".join(rng.choice(WORDS) for _ in range(rng.randint(1, 6)))
            for _ in range(3 + variant)
        ]
        text = "\n".join(lines)
        blank_padded = text.replace("\n", "\n\n", 1) + "\n"
        tasks.append(
            _task(
                f"transforms-line_count-{variant:02d}",
                "notes.txt has some blank lines. Write the number of non-blank lines to count.txt.",
                "line_count",
                blank_padded,
                _exact(str(len(lines)), "count.txt"),
                "easy",
                "notes.txt",
                "count.txt",
            )
        )
        tasks.append(
            _task(
                f"transforms-word_count-{variant:02d}",
                "notes.txt contains text. Write the total number of words to count.txt.",
                "word_count",
                text,
                _exact(str(sum(len(line.split()) for line in lines)), "count.txt"),
                "easy",
                "notes.txt",
                "count.txt",
            )
        )
    for variant in (1, 2):
        text = " ".join(rng.choice(WORDS) for _ in range(3 + variant * 2))
        tasks.append(
            _task(
                f"transforms-char_count-{variant:02d}",
                "title.txt holds a single line. Write its length in characters to len.txt.",
                "char_count",
                f"  {text}  \n",
                _exact(str(len(text)), "len.txt"),
                "easy",
                "title.txt",
                "len.txt",
            )
        )
    return tasks


def case_tasks(rng: random.Random) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for variant in (1, 2):
        text = " ".join(rng.choice(WORDS).capitalize() for _ in range(4 + variant))
        tasks.append(
            _task(
                f"transforms-uppercase-{variant:02d}",
                "headline.txt holds a headline. Write it in upper case to shout.txt.",
                "uppercase",
                text,
                _exact(text.upper(), "shout.txt"),
                "easy",
                "headline.txt",
                "shout.txt",
            )
        )
        tasks.append(
            _task(
                f"transforms-lowercase-{variant:02d}",
                "headline.txt holds a headline. Write it in lower case to quiet.txt.",
                "lowercase",
                text,
                _exact(text.lower(), "quiet.txt"),
                "easy",
                "headline.txt",
                "quiet.txt",
            )
        )
    return tasks


def build_tasks() -> list[dict[str, Any]]:
    rng = random.Random(2026)
    return (
        numeric_tasks(rng) + sort_tasks(rng) + line_tasks(rng) + count_tasks(rng) + case_tasks(rng)
    )


def render(task: dict[str, Any]) -> str:
    return yaml.safe_dump(task, sort_keys=False, allow_unicode=True)


def main() -> None:
    SUITE.mkdir(parents=True, exist_ok=True)
    for task in build_tasks():
        out = SUITE / f"{task['id']}.yaml"
        out.write_text(render(task), encoding="utf-8", newline="\n")
    print(f"wrote {len(build_tasks())} tasks to {SUITE}")


if __name__ == "__main__":
    main()
