"""FastAPI application entrypoint.

Wires together configuration, logging, LangSmith tracing, the database, the
semantic cache, and the API routers. Startup is idempotent: tables are created
and the FAISS cache index is loaded on boot. Heavy model weights (embeddings)
are loaded lazily on first use to keep startup fast.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import __version__
from app.api.routes import cache as cache_routes
from app.api.routes import chat as chat_routes
from app.api.routes import health as health_routes
from app.config import get_settings
from app.core.logging import configure_logging, get_logger
from app.core.observability import configure_langsmith
from app.db.database import init_db
from app.middleware.semantic_cache import get_semantic_cache

settings = get_settings()
configure_logging(settings.log_level)
configure_langsmith(settings)
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialise subsystems on startup; nothing to tear down on shutdown."""
    logger.info("Starting %s v%s", settings.app_name, __version__)
    settings.ensure_directories()
    init_db()
    # Eagerly load (or create) the FAISS cache index; cheap and fail-fast.
    get_semantic_cache().load()
    logger.info("Startup complete. API prefix: %s", settings.api_prefix)
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title=settings.app_name,
    version=__version__,
    description=(
        "Multi-Agent Cyber Forensic & Legal Investigation Assistant with a "
        "Hybrid Semantic Cache (FAISS + SQLite, LRU) and Advanced RAG."
    ),
    lifespan=lifespan,
)

# CORS - permissive by default for the Streamlit frontend / local development.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Routers (all mounted under the configured API prefix).
app.include_router(health_routes.router, prefix=settings.api_prefix)
app.include_router(chat_routes.router, prefix=settings.api_prefix)
app.include_router(cache_routes.router, prefix=settings.api_prefix)


@app.get("/", tags=["system"])
async def root() -> dict:
    """Friendly root pointing at the docs."""
    return {
        "name": settings.app_name,
        "version": __version__,
        "docs": "/docs",
        "health": f"{settings.api_prefix}/health",
    }
