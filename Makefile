.PHONY: install dev test lint typecheck migrate eval up down

install:
	uv sync

dev:
	uv run uvicorn app.main:create_app --factory --reload --port 8000

test:
	uv run pytest -q

lint:
	uv run ruff check .

typecheck:
	uv run mypy app

migrate:
	mkdir -p data
	uv run alembic upgrade head

eval:
	uv run python -m app.evals.runner --json

eval-live:
	uv run python -m app.evals.runner --live --json

up:
	docker compose up --build -d

down:
	docker compose down
