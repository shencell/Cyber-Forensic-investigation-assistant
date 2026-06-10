"""Hybrid semantic cache: FAISS (vectors) + SQLite (metadata) with LRU eviction.

This is the core caching engine described in the architecture spec.

Design
------
* **FAISS** holds normalised e5 embeddings in an ``IndexIDMap2`` wrapping an
  ``IndexFlatIP`` index. Because vectors are L2-normalised, inner product equals
  cosine similarity. The FAISS *vector id* is the SQLite primary key, keeping
  the two stores synchronised.
* **SQLite** (:class:`SemanticCacheEntry`) holds the prompt, response, sources
  and the ``last_accessed`` timestamp used for eviction.

Flow
----
* ``search`` embeds the (already normalised + rewritten) query, finds the single
  nearest neighbour, and returns a :class:`CacheHit` when similarity is at or
  above the configured threshold. A hit refreshes ``last_accessed`` and bumps
  ``hit_count``.
* ``add`` inserts a new prompt/response pair. When the cache is at capacity it
  first evicts the Least-Recently-Used row from *both* SQLite and FAISS, then
  inserts the newcomer.

All public methods are synchronous and guarded by a re-entrant lock; async
callers invoke them through ``run_in_threadpool``.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
from sqlalchemy import func, select

from app.config import Settings, get_settings
from app.core.logging import get_logger
from app.db.database import session_scope
from app.db.models import SemanticCacheEntry
from app.llm.embeddings import E5Embeddings, get_embeddings

logger = get_logger(__name__)


@dataclass
class CacheHit:
    """Result of a successful cache lookup."""

    vector_id: int
    prompt: str
    response: str
    agent: str
    sources: list = field(default_factory=list)
    similarity: float = 0.0
    hit_count: int = 0


class SemanticCache:
    """FAISS + SQLite semantic cache with an LRU eviction policy."""

    def __init__(
        self,
        embeddings: E5Embeddings | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._embeddings = embeddings or get_embeddings()
        self._dim = self._settings.embedding_dimension
        self._threshold = self._settings.cache_similarity_threshold
        self._max_records = self._settings.cache_max_records
        self._lock = threading.RLock()
        self._index = None  # lazily built / loaded faiss index

    # ------------------------------------------------------------------ index
    def _new_index(self):
        import faiss

        return faiss.IndexIDMap2(faiss.IndexFlatIP(self._dim))

    def _ensure_index(self):
        """Load the FAISS index from disk, or create an empty one."""
        if self._index is not None:
            return self._index

        import faiss

        path = self._settings.faiss_index_path
        if path.exists():
            try:
                self._index = faiss.read_index(str(path))
                logger.info("Loaded FAISS cache index (%s vectors).", self._index.ntotal)
            except Exception as exc:  # pragma: no cover - corrupt index recovery
                logger.warning("Failed to read FAISS index (%s); recreating.", exc)
                self._index = self._new_index()
        else:
            self._index = self._new_index()
            logger.info("Created new empty FAISS cache index (dim=%s).", self._dim)
        return self._index

    def _persist_index(self) -> None:
        import faiss

        path = self._settings.faiss_index_path
        path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(path))

    def load(self) -> None:
        """Eagerly initialise the index (called during app startup)."""
        with self._lock:
            self._ensure_index()

    # ------------------------------------------------------------------ search
    def search(self, query_text: str) -> CacheHit | None:
        """Return a :class:`CacheHit` when a sufficiently similar entry exists."""
        with self._lock:
            index = self._ensure_index()
            if index.ntotal == 0:
                return None

            vector = self._embeddings.embed_query_np(query_text).reshape(1, -1)
            similarities, ids = index.search(vector, 1)
            best_id = int(ids[0][0])
            best_score = float(similarities[0][0])

            if best_id == -1 or best_score < self._threshold:
                logger.info(
                    "Cache MISS (best_score=%.4f < threshold=%.2f).",
                    best_score,
                    self._threshold,
                )
                return None

            # Fetch metadata + refresh LRU bookkeeping atomically.
            with session_scope() as session:
                entry = session.get(SemanticCacheEntry, best_id)
                if entry is None:
                    # Drift: vector exists but row was removed. Drop the vector.
                    logger.warning("FAISS/SQLite drift for id=%s; removing vector.", best_id)
                    self._remove_vector(best_id)
                    return None

                entry.last_accessed = datetime.now(timezone.utc)
                entry.hit_count += 1
                hit = CacheHit(
                    vector_id=entry.id,
                    prompt=entry.prompt,
                    response=entry.response,
                    agent=entry.agent,
                    sources=json.loads(entry.sources or "[]"),
                    similarity=best_score,
                    hit_count=entry.hit_count,
                )

            logger.info("Cache HIT (id=%s, similarity=%.4f).", hit.vector_id, best_score)
            return hit

    # --------------------------------------------------------------------- add
    def add(
        self,
        prompt: str,
        normalized_prompt: str,
        response: str,
        agent: str = "legal_rag",
        sources: list | None = None,
    ) -> int:
        """Insert a new prompt/response pair, evicting LRU rows if at capacity."""
        with self._lock:
            self._ensure_index()
            self._evict_if_full()

            sources_json = json.dumps(sources or [], ensure_ascii=False)
            now = datetime.now(timezone.utc)

            with session_scope() as session:
                entry = SemanticCacheEntry(
                    prompt=prompt,
                    normalized_prompt=normalized_prompt,
                    response=response,
                    agent=agent,
                    sources=sources_json,
                    hit_count=0,
                    created_at=now,
                    last_accessed=now,
                )
                session.add(entry)
                session.flush()  # assign primary key
                new_id = entry.id

            # Embed against the normalised prompt so lookups/inserts are aligned.
            vector = self._embeddings.embed_query_np(normalized_prompt).reshape(1, -1)
            self._index.add_with_ids(vector, np.array([new_id], dtype="int64"))
            self._persist_index()

            logger.info("Cache STORE (id=%s, total=%s).", new_id, self._index.ntotal)
            return new_id

    # ---------------------------------------------------------------- eviction
    def _evict_if_full(self) -> None:
        """Evict LRU rows from SQLite + FAISS until under capacity."""
        with session_scope() as session:
            count = session.scalar(select(func.count()).select_from(SemanticCacheEntry)) or 0

        # Leave room for the row we are about to insert.
        while count >= self._max_records:
            with session_scope() as session:
                victim = session.scalar(
                    select(SemanticCacheEntry).order_by(SemanticCacheEntry.last_accessed.asc()).limit(1)
                )
                if victim is None:
                    return
                victim_id = victim.id
                session.delete(victim)

            self._remove_vector(victim_id)
            logger.info("LRU eviction: removed cache id=%s.", victim_id)
            count -= 1

    def _remove_vector(self, vector_id: int) -> None:
        try:
            self._index.remove_ids(np.array([vector_id], dtype="int64"))
            self._persist_index()
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("Failed to remove vector id=%s from FAISS (%s).", vector_id, exc)

    # ------------------------------------------------------------------- admin
    def stats(self) -> dict:
        """Return cache size/capacity statistics."""
        with self._lock:
            index = self._ensure_index()
            with session_scope() as session:
                rows = session.scalar(select(func.count()).select_from(SemanticCacheEntry)) or 0
                total_hits = session.scalar(select(func.sum(SemanticCacheEntry.hit_count))) or 0
            return {
                "sqlite_records": int(rows),
                "faiss_vectors": int(index.ntotal),
                "capacity": self._max_records,
                "similarity_threshold": self._threshold,
                "total_cache_hits": int(total_hits),
            }

    def clear(self) -> None:
        """Wipe all cache rows and vectors."""
        with self._lock:
            with session_scope() as session:
                session.query(SemanticCacheEntry).delete()
            self._index = self._new_index()
            self._persist_index()
            logger.info("Semantic cache cleared.")


# Process-wide singleton, wired during application startup.
_cache_singleton: SemanticCache | None = None


def get_semantic_cache() -> SemanticCache:
    """Return the shared :class:`SemanticCache` instance."""
    global _cache_singleton
    if _cache_singleton is None:
        _cache_singleton = SemanticCache()
    return _cache_singleton
