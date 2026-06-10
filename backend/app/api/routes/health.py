"""Liveness / readiness + system information endpoint."""

from __future__ import annotations

from fastapi import APIRouter

from app import __version__
from app.api.schemas import HealthResponse
from app.config import get_settings
from app.middleware.semantic_cache import get_semantic_cache
from app.vectorstore.chroma_store import collection_count

router = APIRouter(tags=["system"])


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Report service status and key subsystem readiness."""
    settings = get_settings()
    return HealthResponse(
        status="ok",
        app=settings.app_name,
        version=__version__,
        gemini_configured=bool(settings.google_api_key),
        langsmith_tracing=settings.langchain_tracing_v2,
        document_chunks=collection_count(),
        cache=get_semantic_cache().stats(),
    )
