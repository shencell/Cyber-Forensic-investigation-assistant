"""Centralised application configuration.

All runtime settings are loaded from environment variables (and an optional
``.env`` file) using ``pydantic-settings``. A single cached :class:`Settings`
instance is exposed via :func:`get_settings` so the configuration is parsed
exactly once per process.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Resolve important on-disk locations relative to the backend package root so
# the service behaves identically regardless of the current working directory.
BACKEND_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_STORAGE_DIR = BACKEND_ROOT / "storage"
DEFAULT_DATA_DIR = BACKEND_ROOT / "data"


class Settings(BaseSettings):
    """Strongly-typed application settings sourced from the environment."""

    model_config = SettingsConfigDict(
        env_file=(BACKEND_ROOT.parent / ".env", BACKEND_ROOT / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ----- General -----
    app_name: str = "Cyber Forensic & Legal Investigation Assistant"
    api_prefix: str = Field(default="/api/v1", alias="API_PREFIX")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    # ----- Google Gemini -----
    google_api_key: str = Field(default="", alias="GOOGLE_API_KEY")
    gemini_model: str = Field(default="gemini-3.1-flash-lite", alias="GEMINI_MODEL")
    gemini_rewrite_model: str = Field(
        default="gemini-3.1-flash-lite", alias="GEMINI_REWRITE_MODEL"
    )
    llm_temperature: float = Field(default=0.1, alias="LLM_TEMPERATURE")

    # ----- Embeddings -----
    embedding_model: str = Field(
        default="intfloat/multilingual-e5-base", alias="EMBEDDING_MODEL"
    )
    embedding_dimension: int = Field(default=768, alias="EMBEDDING_DIMENSION")
    embedding_device: str = Field(default="cpu", alias="EMBEDDING_DEVICE")

    # ----- LangSmith -----
    langchain_tracing_v2: bool = Field(default=False, alias="LANGCHAIN_TRACING_V2")
    langchain_endpoint: str = Field(
        default="https://api.smith.langchain.com", alias="LANGCHAIN_ENDPOINT"
    )
    langchain_api_key: str = Field(default="", alias="LANGCHAIN_API_KEY")
    langchain_project: str = Field(
        default="cyber-forensic-assistant", alias="LANGCHAIN_PROJECT"
    )

    # ----- Semantic cache -----
    cache_similarity_threshold: float = Field(
        default=0.92, alias="CACHE_SIMILARITY_THRESHOLD"
    )
    cache_max_records: int = Field(default=1000, alias="CACHE_MAX_RECORDS")

    # ----- Retrieval -----
    rag_top_k: int = Field(default=4, alias="RAG_TOP_K")
    chunk_size: int = Field(default=1000, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=150, alias="CHUNK_OVERLAP")

    # ----- Storage locations -----
    storage_dir: Path = Field(default=DEFAULT_STORAGE_DIR)
    data_dir: Path = Field(default=DEFAULT_DATA_DIR)

    @field_validator("storage_dir", "data_dir", mode="before")
    @classmethod
    def _coerce_path(cls, value: str | Path) -> Path:
        return Path(value)

    # ----- Derived paths (computed, not read from env) -----
    @property
    def forensic_db_path(self) -> Path:
        """SQLite file holding forensic logs + cache metadata."""
        return self.storage_dir / "forensic.sqlite3"

    @property
    def sqlalchemy_url(self) -> str:
        # Synchronous SQLite engine; blocking calls are off-loaded to a thread
        # pool from the async request handlers (see ``app.core.concurrency``).
        return f"sqlite+pysqlite:///{self.forensic_db_path.as_posix()}"

    @property
    def chroma_dir(self) -> Path:
        """Persistent Chroma document vector store directory."""
        return self.storage_dir / "chroma"

    @property
    def chroma_collection(self) -> str:
        return "legal_documents"

    @property
    def faiss_index_path(self) -> Path:
        """On-disk FAISS index backing the semantic cache."""
        return self.storage_dir / "cache" / "faiss.index"

    @property
    def faiss_idmap_path(self) -> Path:
        """Sidecar JSON mapping FAISS positions to cache row ids."""
        return self.storage_dir / "cache" / "faiss_idmap.json"

    @property
    def legal_docs_dir(self) -> Path:
        return self.data_dir / "legal_docs"

    def ensure_directories(self) -> None:
        """Create all runtime directories. Safe to call repeatedly."""
        for path in (
            self.storage_dir,
            self.storage_dir / "cache",
            self.chroma_dir,
            self.legal_docs_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide cached settings instance."""
    settings = Settings()
    settings.ensure_directories()
    return settings
