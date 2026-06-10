"""Semantic cache inspection / management endpoints."""

from __future__ import annotations

from fastapi import APIRouter
from fastapi.concurrency import run_in_threadpool

from app.api.schemas import CacheStatsResponse, SimpleMessage
from app.middleware.semantic_cache import get_semantic_cache

router = APIRouter(prefix="/cache", tags=["cache"])


@router.get("/stats", response_model=CacheStatsResponse)
async def cache_stats() -> CacheStatsResponse:
    """Return current cache size, capacity and hit statistics."""
    stats = await run_in_threadpool(get_semantic_cache().stats)
    return CacheStatsResponse(**stats)


@router.post("/clear", response_model=SimpleMessage)
async def clear_cache() -> SimpleMessage:
    """Wipe all cached entries (SQLite rows + FAISS vectors)."""
    await run_in_threadpool(get_semantic_cache().clear)
    return SimpleMessage(message="Semantic cache cleared.")
