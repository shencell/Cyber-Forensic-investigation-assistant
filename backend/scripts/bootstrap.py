"""One-shot bootstrap run at container startup (idempotent).

Steps:
    1. Initialise the database schema.
    2. Seed mock forensic data if the tables are empty.
    3. Ingest the legal corpus into Chroma if the collection is empty.
    4. Warm the FAISS semantic-cache index.

Each step is a no-op when its work is already done, so this is safe to run on
every boot. The embedding model is downloaded on first ingestion.
"""

from __future__ import annotations

from app.core.logging import configure_logging, get_logger
from app.config import get_settings
from app.db.database import init_db
from app.db.seed import seed_forensic_data
from app.middleware.semantic_cache import get_semantic_cache

logger = get_logger(__name__)


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    logger.info("=== Bootstrap starting ===")

    settings.ensure_directories()

    # 1 + 2: relational schema + mock forensic dataset.
    init_db()
    seed_forensic_data()

    # 3: legal corpus -> Chroma (imported lazily; pulls in heavy ML deps).
    try:
        from scripts.ingest_documents import ingest

        ingest(force=False)
    except Exception as exc:  # pragma: no cover - ingestion is best-effort at boot
        logger.warning("Document ingestion skipped/failed at bootstrap: %s", exc)

    # 4: FAISS cache index.
    try:
        get_semantic_cache().load()
    except Exception as exc:  # pragma: no cover
        logger.warning("Could not preload FAISS cache: %s", exc)

    logger.info("=== Bootstrap complete ===")


if __name__ == "__main__":
    main()
