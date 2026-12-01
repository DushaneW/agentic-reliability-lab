.PHONY: install test lint format typecheck check benchmark validate coverage tasks dashboard clean

install:
	uv sync
	uv pip install -e .

test:
	uv run pytest -q

lint:
	uv run ruff check src tests scripts examples

format:
	uv run ruff format src tests scripts
	uv run ruff check --fix src tests scripts

typecheck:
	uv run mypy -p arl

check: lint typecheck test

coverage:
	uv run pytest -q --cov=arl --cov-report=term-missing

benchmark:
	uv run arl benchmark run benchmarks/smoke

validate:
	uv run arl benchmark validate benchmarks/*/

tasks:
	uv run python scripts/generate_benchmark_tasks.py
	uv run python scripts/generate_transform_tasks.py

dashboard:
	uv run uvicorn arl.dashboard.app:app --reload --port 8000

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache arl.db reports/ *.egg-info build dist
	find . -type d -name __pycache__ -exec rm -rf {} +
