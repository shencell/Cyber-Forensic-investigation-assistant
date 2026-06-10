"""SQLAlchemy ORM models.

Two concerns share the same SQLite database:

* **Forensic domain** (:class:`Case`, :class:`ForensicLog`) - the simulated
  investigation data the Forensic SQL agent queries.
* **Semantic cache** (:class:`SemanticCacheEntry`) - persistent metadata for the
  hybrid FAISS + SQLite cache, including the ``last_accessed`` column that drives
  LRU eviction.
"""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""


class Case(Base):
    """A forensic investigation case (parent of many log events)."""

    __tablename__ = "cases"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    case_number: Mapped[str] = mapped_column(String(32), unique=True, index=True)
    title: Mapped[str] = mapped_column(String(255))
    category: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(32), default="open")
    lead_investigator: Mapped[str] = mapped_column(String(128))
    opened_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)

    logs: Mapped[list["ForensicLog"]] = relationship(
        back_populates="case", cascade="all, delete-orphan"
    )


class ForensicLog(Base):
    """A single forensic / security log event."""

    __tablename__ = "forensic_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    case_id: Mapped[int] = mapped_column(ForeignKey("cases.id"), index=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime, index=True)
    event_type: Mapped[str] = mapped_column(String(64), index=True)
    severity: Mapped[str] = mapped_column(String(16), index=True)
    source_ip: Mapped[str] = mapped_column(String(45))
    dest_ip: Mapped[str] = mapped_column(String(45))
    username: Mapped[str] = mapped_column(String(64), index=True)
    device: Mapped[str] = mapped_column(String(64))
    action: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(32))
    bytes_transferred: Mapped[int] = mapped_column(Integer, default=0)
    country: Mapped[str] = mapped_column(String(64))
    description: Mapped[str] = mapped_column(Text, default="")

    case: Mapped["Case"] = relationship(back_populates="logs")


class SemanticCacheEntry(Base):
    """Persistent metadata for one cached prompt/response pair.

    The integer primary key ``id`` doubles as the FAISS vector id, keeping the
    in-memory vector index and the relational store in lock-step.
    """

    __tablename__ = "semantic_cache"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    prompt: Mapped[str] = mapped_column(Text)
    normalized_prompt: Mapped[str] = mapped_column(Text)
    response: Mapped[str] = mapped_column(Text)
    agent: Mapped[str] = mapped_column(String(64), default="legal_rag")
    sources: Mapped[str] = mapped_column(Text, default="[]")  # JSON-encoded list
    hit_count: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), default=_utcnow
    )
    last_accessed: Mapped[datetime] = mapped_column(
        DateTime, index=True, default=_utcnow
    )
