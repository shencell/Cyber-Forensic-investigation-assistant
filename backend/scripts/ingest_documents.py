"""Ingest the legal corpus into the Chroma document vector store.

Loads every ``.txt`` / ``.md`` / ``.pdf`` file under ``data/legal_docs``, splits
each into overlapping chunks, embeds them with multilingual-e5, and persists the
result to Chroma. Safe to run repeatedly (use ``--force`` to re-index).

Usage:
    python -m scripts.ingest_documents
    python -m scripts.ingest_documents --force
"""

from __future__ import annotations

import argparse
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import get_settings
from app.core.logging import configure_logging, get_logger
from app.vectorstore.chroma_store import add_documents, collection_count, get_vectorstore

logger = get_logger(__name__)

_SUPPORTED_TEXT = {".txt", ".md"}


def _read_pdf(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def _load_file(path: Path) -> str:
    if path.suffix.lower() in _SUPPORTED_TEXT:
        return path.read_text(encoding="utf-8", errors="ignore")
    if path.suffix.lower() == ".pdf":
        return _read_pdf(path)
    return ""


def load_documents(directory: Path) -> list[Document]:
    """Load and chunk every supported file under ``directory``."""
    settings = get_settings()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    documents: list[Document] = []
    files = sorted(p for p in directory.glob("**/*") if p.is_file())
    for path in files:
        text = _load_file(path).strip()
        if not text:
            continue
        chunks = splitter.split_text(text)
        for i, chunk in enumerate(chunks):
            documents.append(
                Document(
                    page_content=chunk,
                    metadata={"source": path.name, "title": path.stem, "chunk": i},
                )
            )
        logger.info("Loaded %s (%s chunks).", path.name, len(chunks))
    return documents


def ingest(force: bool = False) -> int:
    """Run ingestion. Returns the number of chunks in the store afterwards."""
    settings = get_settings()
    settings.ensure_directories()

    existing = collection_count()
    if existing > 0 and not force:
        logger.info("Chroma already has %s chunks; skipping (use --force to reindex).", existing)
        return existing

    if force and existing > 0:
        logger.info("Force reindex: clearing existing collection.")
        store = get_vectorstore()
        try:
            store.reset_collection()
        except Exception:  # pragma: no cover - older chroma fallback
            ids = store.get().get("ids", [])
            if ids:
                store.delete(ids=ids)

    documents = load_documents(settings.legal_docs_dir)
    if not documents:
        logger.warning("No documents found under %s.", settings.legal_docs_dir)
        return 0

    add_documents(documents)
    total = collection_count()
    logger.info("Ingestion complete. Total chunks in store: %s", total)
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest legal documents into Chroma.")
    parser.add_argument("--force", action="store_true", help="Re-index from scratch.")
    args = parser.parse_args()

    configure_logging()
    ingest(force=args.force)


if __name__ == "__main__":
    main()
