.PHONY: setup run bench test lint typecheck

setup:
	uv sync --extra dev

run:
	uv run python -m src.reporting.run_sim --clients 50 --days 500 --seed 42

bench:
	uv run python -m src.reporting.benchmarks --clients 50,500,5000 --days 500 --seed 42

test:
	uv run pytest -v

lint:
	uv run ruff check src tests

typecheck:
	uv run mypy --strict src tests
