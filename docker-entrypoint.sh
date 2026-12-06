#!/bin/sh
set -e

# Single replica by design: the queue and indexes live in one SQLite file.
uv run --no-sync alembic upgrade head
exec "$@"
