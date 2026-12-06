from __future__ import annotations

import sqlite3

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import DeclarativeBase, sessionmaker


class Base(DeclarativeBase):
    pass


def make_engine(url: str) -> Engine:
    if url.startswith("sqlite"):
        engine = create_engine(
            url, connect_args={"check_same_thread": False}, pool_pre_ping=True
        )
    else:
        engine = create_engine(url, pool_pre_ping=True)
    return engine


@event.listens_for(Engine, "connect")
def _enable_sqlite_foreign_keys(dbapi_connection, _record) -> None:
    if isinstance(dbapi_connection, sqlite3.Connection):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


def session_factory(engine: Engine):
    return sessionmaker(bind=engine, expire_on_commit=False)


def sqlite_path_from_url(url: str) -> str:
    if not url.startswith("sqlite"):
        raise ValueError("only sqlite URLs are supported")
    return url.removeprefix("sqlite:///")
