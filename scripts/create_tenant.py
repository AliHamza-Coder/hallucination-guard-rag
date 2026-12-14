"""Create a tenant and print a one-time API key.

Usage:
    uv run python scripts/create_tenant.py "Acme Corp"

The API key is generated locally and only its SHA-256 hash is stored; copy the
printed key now because it cannot be recovered later.
"""

from __future__ import annotations

import argparse
import secrets
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import get_settings  # noqa: E402
from app.db.base import make_engine, session_factory  # noqa: E402
from app.db.models import Base  # noqa: E402
from app.services.tenant_service import create_tenant  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", help="Human-readable tenant name")
    args = parser.parse_args()

    settings = get_settings()
    engine = make_engine(settings.database_url)
    Base.metadata.create_all(engine)
    api_key = secrets.token_urlsafe(32)
    tenant = create_tenant(session_factory(engine), args.name, api_key)
    print(f"tenant_id: {tenant.id}")
    print(f"api_key:   {api_key}")


if __name__ == "__main__":
    main()
