"""Multilingual E5 embeddings.

``intfloat/multilingual-e5-base`` is an asymmetric model: queries must be
prefixed with ``"query: "`` and documents/passages with ``"passage: "``. This
module implements a LangChain-compatible :class:`Embeddings` subclass that
applies the correct prefixes and L2-normalises the output so cosine similarity
reduces to a plain inner product (used by both Chroma and the FAISS cache).

The underlying ``SentenceTransformer`` is loaded lazily and cached as a module
singleton so the (large) model weights are loaded at most once per process.
"""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
from langchain_core.embeddings import Embeddings

from app.config import get_settings
from app.core.logging import get_logger

if TYPE_CHECKING:  # pragma: no cover
    from sentence_transformers import SentenceTransformer

logger = get_logger(__name__)


@lru_cache(maxsize=1)
def _load_model() -> "SentenceTransformer":
    """Load and cache the SentenceTransformer model (heavy import, lazy)."""
    from sentence_transformers import SentenceTransformer

    settings = get_settings()
    logger.info(
        "Loading embedding model '%s' on device '%s'...",
        settings.embedding_model,
        settings.embedding_device,
    )
    model = SentenceTransformer(
        settings.embedding_model,
        device=settings.embedding_device,
        cache_folder=str(settings.storage_dir / "hf_cache"),
    )
    logger.info("Embedding model loaded (dim=%s).", model.get_sentence_embedding_dimension())
    return model


class E5Embeddings(Embeddings):
    """LangChain ``Embeddings`` implementation for multilingual-e5."""

    def __init__(self, query_prefix: str = "query: ", passage_prefix: str = "passage: ") -> None:
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix

    def _encode(self, texts: list[str]) -> list[list[float]]:
        model = _load_model()
        vectors = model.encode(
            texts,
            normalize_embeddings=True,  # enables cosine == dot product
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._encode([f"{self.passage_prefix}{t}" for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._encode([f"{self.query_prefix}{text}"])[0]

    def embed_query_np(self, text: str) -> np.ndarray:
        """Return a single normalised query vector as a ``float32`` ndarray.

        Convenience for the FAISS cache, which works directly with numpy arrays.
        """
        return np.asarray(self.embed_query(text), dtype=np.float32)


@lru_cache(maxsize=1)
def get_embeddings() -> E5Embeddings:
    """Return the process-wide embeddings instance."""
    return E5Embeddings()
