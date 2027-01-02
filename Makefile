.PHONY: install data smoke lint typecheck test check

install:
	uv sync --locked

data:
	uv run python -m rule_out.data

smoke:
	uv run python scripts/train.py --config configs/smoke.yaml
	uv run python scripts/evaluate.py --config configs/smoke.yaml

lint:
	uv run ruff check .
	uv run ruff format --check .

typecheck:
	uv run mypy

test:
	uv run pytest

check: lint typecheck test
