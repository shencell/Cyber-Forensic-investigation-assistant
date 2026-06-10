"""ChromaDB-backed document vector store.

Holds the chunked legal corpus (e.g. UU ITE) embedded with multilingual-e5 and
exposes a similarity retriever for the Legal RAG agent. The store is persisted
to disk so ingestion only has to run once.
"""

from __future__ import annotations

from functools import lru_cache

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever

from app.config import get_settings
from app.core.logging import get_logger
from app.llm.embeddings import get_embeddings

logger = get_logger(__name__)


@lru_cache(maxsize=1)
def get_vectorstore() -> Chroma:
    """Return the persistent Chroma collection (created on first access)."""
    settings = get_settings()
    settings.ensure_directories()
    logger.info("Opening Chroma collection '%s' at %s", settings.chroma_collection, settings.chroma_dir)
    return Chroma(
        collection_name=settings.chroma_collection,
        embedding_function=get_embeddings(),
        persist_directory=str(settings.chroma_dir),
    )


def get_retriever(k: int | None = None) -> VectorStoreRetriever:
    """Return a similarity-search retriever for the legal corpus."""
    settings = get_settings()
    return get_vectorstore().as_retriever(
        search_type="similarity",
        search_kwargs={"k": k or settings.rag_top_k},
    )


def add_documents(documents: list[Document]) -> int:
    """Embed and persist a batch of documents. Returns the number added."""
    if not documents:
        return 0
    store = get_vectorstore()
    store.add_documents(documents)
    logger.info("Added %s document chunks to Chroma.", len(documents))
    return len(documents)


def collection_count() -> int:
    """Return how many chunks are currently stored (0 if empty/unavailable)."""
    try:
        return get_vectorstore()._collection.count()  # noqa: SLF001 - Chroma internal
    except Exception:  # pragma: no cover - defensive
        return 0
