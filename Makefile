.PHONY: install lint typecheck test check

install:
	uv sync --locked

lint:
	uv run ruff check .
	uv run ruff format --check .

typecheck:
	uv run mypy

test:
	uv run pytest

check: lint typecheck test
