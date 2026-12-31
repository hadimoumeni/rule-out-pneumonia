.PHONY: install data lint typecheck test check

install:
	uv sync --locked

data:
	uv run python -m rule_out.data

lint:
	uv run ruff check .
	uv run ruff format --check .

typecheck:
	uv run mypy

test:
	uv run pytest

check: lint typecheck test
