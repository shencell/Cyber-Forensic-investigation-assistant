"""LangSmith (LLMOps) tracing bootstrap.

LangChain reads its tracing configuration from a handful of environment
variables. We mirror the typed settings into ``os.environ`` *before* any
LangChain object is instantiated so every LLM / chain / agent invocation is
automatically traced when tracing is enabled.
"""

from __future__ import annotations

import os

from app.config import Settings
from app.core.logging import get_logger

logger = get_logger(__name__)


def configure_langsmith(settings: Settings) -> None:
    """Export LangSmith env vars based on the application settings."""
    if not settings.langchain_tracing_v2:
        # Explicitly disable to avoid accidental tracing from a stale shell env.
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
        os.environ.pop("LANGSMITH_TRACING", None)
        logger.info("LangSmith tracing is DISABLED.")
        return

    if not settings.langchain_api_key:
        logger.warning(
            "LANGCHAIN_TRACING_V2 is true but LANGCHAIN_API_KEY is empty; "
            "tracing will be skipped."
        )
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
        return

    # Support both the legacy LANGCHAIN_* and the newer LANGSMITH_* prefixes.
    env = {
        "LANGCHAIN_TRACING_V2": "true",
        "LANGSMITH_TRACING": "true",
        "LANGCHAIN_ENDPOINT": settings.langchain_endpoint,
        "LANGSMITH_ENDPOINT": settings.langchain_endpoint,
        "LANGCHAIN_API_KEY": settings.langchain_api_key,
        "LANGSMITH_API_KEY": settings.langchain_api_key,
        "LANGCHAIN_PROJECT": settings.langchain_project,
        "LANGSMITH_PROJECT": settings.langchain_project,
    }
    os.environ.update(env)
    logger.info(
        "LangSmith tracing ENABLED (project=%s, endpoint=%s).",
        settings.langchain_project,
        settings.langchain_endpoint,
    )
