"""Shared agent contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class AgentType(str, Enum):
    """Identifiers for the three specialised agents."""

    LEGAL_RAG = "legal_rag"
    FORENSIC_SQL = "forensic_sql"
    DATA_ANALYTICS = "data_analytics"


@dataclass
class AgentResponse:
    """Uniform response returned by every agent.

    Optional fields are populated only by the agents that produce them
    (e.g. ``sql``/``data`` for the SQL agent, ``chart`` for the analytics agent).
    """

    answer: str
    agent: AgentType
    sources: list[dict] = field(default_factory=list)
    sql: str | None = None
    data: list[dict] | None = None
    columns: list[str] | None = None
    chart: str | None = None  # base64-encoded PNG
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "answer": self.answer,
            "agent": self.agent.value,
            "sources": self.sources,
            "sql": self.sql,
            "data": self.data,
            "columns": self.columns,
            "chart": self.chart,
            "metadata": self.metadata,
        }
