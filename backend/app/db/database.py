"""Database engine and session management.

A single synchronous SQLAlchemy engine is shared across the process. Async
request handlers off-load blocking DB work to a worker thread via
``app.core`` helpers / ``fastapi.concurrency.run_in_threadpool``.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from sqlalchemy import Engine, URL, create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.config import get_settings
from app.core.logging import get_logger
from app.db.models import Base

logger = get_logger(__name__)

_settings = get_settings()

# Build the URL via ``URL.create`` so absolute filesystem paths containing
# spaces or drive letters (common on Windows) are passed through verbatim
# without any URL parsing/encoding surprises.
_DB_URL = URL.create(
    "sqlite+pysqlite",
    database=str(_settings.forensic_db_path),
)

# ``check_same_thread=False`` lets the connection be reused across the thread
# pool; SQLAlchemy's session scoping keeps usage safe.
engine: Engine = create_engine(
    _DB_URL,
    connect_args={"check_same_thread": False},
    pool_pre_ping=True,
    future=True,
)

SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def init_db() -> None:
    """Create all tables if they do not yet exist (idempotent)."""
    _settings.ensure_directories()
    Base.metadata.create_all(bind=engine)
    logger.info("Database initialised at %s", _settings.forensic_db_path)


@contextmanager
def session_scope() -> Iterator[Session]:
    """Provide a transactional scope around a series of operations."""
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
