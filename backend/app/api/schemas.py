"""Pydantic request/response models for the public API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    """A single conversation turn supplied by the client (optional)."""

    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    """Incoming chat request."""

    message: str = Field(..., min_length=1, description="User query (any phrasing).")
    session_id: str = Field(
        default="default", description="Conversation id for history tracking."
    )
    history: list[ChatMessage] | None = Field(
        default=None,
        description=(
            "Optional client-supplied history. When omitted, server-side session "
            "history is used for contextual query rewriting."
        ),
    )


class SourceItem(BaseModel):
    source: str = ""
    title: str = ""
    snippet: str = ""


class ChatResponse(BaseModel):
    """Full pipeline response with rich debug/observability fields."""

    answer: str
    agent: str
    route: str
    is_cacheable: bool
    cached: bool
    similarity: float | None = None
    routing_reason: str | None = None

    # Pipeline transparency
    original_query: str
    normalized_query: str
    rewritten_query: str
    latency_ms: float

    # Agent-specific payloads
    sources: list[SourceItem] = Field(default_factory=list)
    sql: str | None = None
    data: list[dict[str, Any]] | None = None
    columns: list[str] | None = None
    chart: str | None = None  # base64 PNG

    metadata: dict[str, Any] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    status: str
    app: str
    version: str
    gemini_configured: bool
    langsmith_tracing: bool
    document_chunks: int
    cache: dict[str, Any]


class CacheStatsResponse(BaseModel):
    sqlite_records: int
    faiss_vectors: int
    capacity: int
    similarity_threshold: float
    total_cache_hits: int


class SimpleMessage(BaseModel):
    message: str
