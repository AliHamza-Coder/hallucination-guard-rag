.PHONY: install install-ocr dev test lint typecheck migrate eval up down

install:
	uv sync

install-ocr:
	uv sync --extra ocr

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

hallucination-check:
	uv run python scripts/live_hallucination_check.py --in-limit 12 --out-limit 10

hallucination-check-real:
	uv run python scripts/live_hallucination_check.py --real-embeddings --in-limit 12 --out-limit 10

hallucination-check-full:
	uv run python scripts/live_hallucination_check.py --real-embeddings --in-limit 40 --out-limit 15

up:
	docker compose up --build -d

down:
	docker compose down
