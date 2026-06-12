"""Hybrid semantic cache built on the ``hybrid-semantic-cache`` library.

Vector similarity search is delegated to
:class:`hybrid_semantic_cache.vector_store.VectorStore` (FAISS ``IndexFlatIP``
with a positional metadata list), while SQLite (:class:`SemanticCacheEntry`)
remains the durable metadata store whose ``last_accessed`` column drives the
LRU eviction policy.

Adapter notes (library v0.1.1)
------------------------------
The library is deliberately minimal, so this adapter supplies the pieces the
application needs on top of it:

* **Embedding injection** - vectors are produced by the project's multilingual
  e5 embedder (including the model-required ``"query: "`` prefix) and handed to
  the library pre-computed. The library's own ``TextEmbedder`` module is never
  imported, so no second SentenceTransformer model is loaded into memory.
* **ID mapping** - each positional metadata slot stores ``{"cache_id": pk}``,
  linking a FAISS position to its SQLite row.
* **Persistence** - v0.1.1 keeps everything in memory; the adapter saves the
  FAISS index plus a JSON sidecar of positional ids, and restores both on boot.
  If either artifact is missing or inconsistent, the cache resets to empty
  (safe: it is only a cache) so FAISS and SQLite never drift apart.
* **LRU eviction** - the library has no removal API and its metadata list is
  positional, so eviction *rebuilds* the store from reconstructed vectors minus
  the evicted entries. At cache scale (<= ``CACHE_MAX_RECORDS`` x 768 floats)
  a rebuild is a few megabytes of memory copy - negligible.

All public methods are synchronous and guarded by a re-entrant lock; async
callers invoke them through ``run_in_threadpool``.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
from hybrid_semantic_cache.vector_store import VectorStore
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


def rebuild_excluding(store: VectorStore, drop_ids: set[int], dimension: int) -> VectorStore:
    """Return a fresh library ``VectorStore`` without the dropped cache ids.

    ``IndexFlatIP`` supports ``reconstruct_n``, so the surviving vectors are
    copied out and re-added in their original order, keeping the library's
    positional metadata list aligned with the index.
    """
    fresh = VectorStore(dimension=dimension)
    total = store.index.ntotal
    if total == 0:
        return fresh

    vectors = store.index.reconstruct_n(0, total)
    keep_rows = [
        i
        for i, meta in enumerate(store.metadata[:total])
        if meta.get("cache_id") not in drop_ids
    ]
    if keep_rows:
        kept_vectors = np.ascontiguousarray(vectors[keep_rows], dtype="float32")
        kept_meta = [store.metadata[i] for i in keep_rows]
        fresh.add_to_index(kept_vectors, kept_meta)
    return fresh


class SemanticCache:
    """FAISS (via hybrid-semantic-cache) + SQLite cache with LRU eviction."""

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
        self._store: VectorStore | None = None

    # ------------------------------------------------------------------ store
    def _ensure_store(self) -> VectorStore:
        """Restore the vector store from disk, or start a consistent empty one."""
        if self._store is not None:
            return self._store

        restored = self._try_load_from_disk()
        if restored is not None:
            self._store = restored
            logger.info(
                "Restored semantic cache (%s vectors) via hybrid-semantic-cache.",
                restored.index.ntotal,
            )
            return self._store

        # No (valid) on-disk state: start empty and purge any orphaned SQLite
        # rows so the two stores remain in lock-step.
        self._store = VectorStore(dimension=self._dim)
        with session_scope() as session:
            orphans = session.query(SemanticCacheEntry).delete()
        if orphans:
            logger.warning(
                "Semantic cache reset: removed %s orphaned SQLite rows.", orphans
            )
        else:
            logger.info("Created new empty semantic cache (dim=%s).", self._dim)
        return self._store

    def _try_load_from_disk(self) -> VectorStore | None:
        """Load index + positional-id sidecar; ``None`` when absent/inconsistent."""
        import faiss

        index_path = self._settings.faiss_index_path
        idmap_path = self._settings.faiss_idmap_path
        if not (index_path.exists() and idmap_path.exists()):
            return None

        try:
            index = faiss.read_index(str(index_path))
            ids: list[int] = json.loads(idmap_path.read_text(encoding="utf-8"))
            if index.d != self._dim or index.ntotal != len(ids):
                raise ValueError(
                    f"index(d={index.d}, n={index.ntotal}) does not match "
                    f"sidecar(n={len(ids)}) / dim={self._dim}"
                )
            store = VectorStore(dimension=self._dim)
            store.index = index
            store.metadata = [{"cache_id": int(i)} for i in ids]
            return store
        except Exception as exc:
            logger.warning("Could not restore semantic cache (%s); resetting.", exc)
            return None

    def _persist(self) -> None:
        import faiss

        index_path = self._settings.faiss_index_path
        index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._store.index, str(index_path))
        ids = [meta["cache_id"] for meta in self._store.metadata]
        self._settings.faiss_idmap_path.write_text(
            json.dumps(ids), encoding="utf-8"
        )

    def load(self) -> None:
        """Eagerly initialise the store (called during app startup)."""
        with self._lock:
            self._ensure_store()

    # ------------------------------------------------------------------ search
    def search(self, query_text: str) -> CacheHit | None:
        """Return a :class:`CacheHit` when a sufficiently similar entry exists."""
        with self._lock:
            store = self._ensure_store()
            if store.index.ntotal == 0:
                return None

            vector = self._embeddings.embed_query_np(query_text)
            score, meta = store.search(vector)

            if meta is None or score < self._threshold:
                logger.info(
                    "Cache MISS (best_score=%.4f < threshold=%.2f).",
                    score,
                    self._threshold,
                )
                return None

            cache_id = int(meta["cache_id"])
            with session_scope() as session:
                entry = session.get(SemanticCacheEntry, cache_id)
                if entry is None:
                    # Drift: vector exists but row was removed. Drop the vector.
                    logger.warning(
                        "FAISS/SQLite drift for id=%s; rebuilding store.", cache_id
                    )
                    self._store = rebuild_excluding(store, {cache_id}, self._dim)
                    self._persist()
                    return None

                entry.last_accessed = datetime.now(timezone.utc)
                entry.hit_count += 1
                hit = CacheHit(
                    vector_id=entry.id,
                    prompt=entry.prompt,
                    response=entry.response,
                    agent=entry.agent,
                    sources=json.loads(entry.sources or "[]"),
                    similarity=float(score),
                    hit_count=entry.hit_count,
                )

            logger.info("Cache HIT (id=%s, similarity=%.4f).", cache_id, score)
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
            self._ensure_store()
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
            self._store.add_to_index(vector, [{"cache_id": new_id}])
            self._persist()

            logger.info(
                "Cache STORE (id=%s, total=%s).", new_id, self._store.index.ntotal
            )
            return new_id

    # ---------------------------------------------------------------- eviction
    def _evict_if_full(self) -> None:
        """Evict LRU rows from SQLite and rebuild the vector store without them."""
        with session_scope() as session:
            count = session.scalar(select(func.count()).select_from(SemanticCacheEntry)) or 0

        if count < self._max_records:
            return

        # Leave room for the row we are about to insert.
        n_evict = count - self._max_records + 1
        with session_scope() as session:
            victims = session.scalars(
                select(SemanticCacheEntry)
                .order_by(SemanticCacheEntry.last_accessed.asc())
                .limit(n_evict)
            ).all()
            victim_ids = {v.id for v in victims}
            for victim in victims:
                session.delete(victim)

        self._store = rebuild_excluding(self._store, victim_ids, self._dim)
        logger.info("LRU eviction: removed cache ids=%s.", sorted(victim_ids))

    # ------------------------------------------------------------------- admin
    def stats(self) -> dict:
        """Return cache size/capacity statistics."""
        with self._lock:
            store = self._ensure_store()
            with session_scope() as session:
                rows = session.scalar(select(func.count()).select_from(SemanticCacheEntry)) or 0
                total_hits = session.scalar(select(func.sum(SemanticCacheEntry.hit_count))) or 0
            return {
                "sqlite_records": int(rows),
                "faiss_vectors": int(store.index.ntotal),
                "capacity": self._max_records,
                "similarity_threshold": self._threshold,
                "total_cache_hits": int(total_hits),
            }

    def clear(self) -> None:
        """Wipe all cache rows and vectors."""
        with self._lock:
            with session_scope() as session:
                session.query(SemanticCacheEntry).delete()
            self._store = VectorStore(dimension=self._dim)
            self._persist()
            logger.info("Semantic cache cleared.")


# Process-wide singleton, wired during application startup.
_cache_singleton: SemanticCache | None = None


def get_semantic_cache() -> SemanticCache:
    """Return the shared :class:`SemanticCache` instance."""
    global _cache_singleton
    if _cache_singleton is None:
        _cache_singleton = SemanticCache()
    return _cache_singleton
