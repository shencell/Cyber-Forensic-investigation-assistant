"""Google Gemini chat-model factory.

Wraps :class:`ChatGoogleGenerativeAI` with the project's configured model ids.
Instances are cached per (model, temperature) so the same client is reused
across requests, which keeps connection pools warm and LangSmith traces tidy.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from langchain_google_genai import ChatGoogleGenerativeAI

from app.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)


def message_text(message: Any) -> str:
    """Extract plain text from a LangChain message, robust across model versions.

    Older Gemini models (1.5) return ``content`` as a plain ``str``. Newer ones
    (Gemini 3.x, especially with reasoning) may return a *list* of content blocks
    (dicts like ``{"type": "text", "text": ...}`` or objects with a ``.text``
    attribute). This normalises both forms to a single string and ignores
    non-text blocks (e.g. thinking/tool blocks).
    """
    content = getattr(message, "content", message)

    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                # Only keep textual blocks; skip 'thinking', tool calls, etc.
                if block.get("type") in (None, "text") and isinstance(block.get("text"), str):
                    parts.append(block["text"])
            else:
                text = getattr(block, "text", None)
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return str(content)


@lru_cache(maxsize=8)
def _build_llm(model: str, temperature: float) -> ChatGoogleGenerativeAI:
    settings = get_settings()
    if not settings.google_api_key:
        logger.warning(
            "GOOGLE_API_KEY is not set - Gemini calls will fail until it is "
            "provided via the environment / .env file."
        )
    return ChatGoogleGenerativeAI(
        model=model,
        temperature=temperature,
        google_api_key=settings.google_api_key or None,
        # Avoid blocking on transient network hiccups indefinitely.
        timeout=60,
        max_retries=2,
    )


def get_llm(temperature: float | None = None, model: str | None = None) -> ChatGoogleGenerativeAI:
    """Return the primary reasoning/generation model (Gemini 3.1 Flash-Lite)."""
    settings = get_settings()
    return _build_llm(
        model or settings.gemini_model,
        settings.llm_temperature if temperature is None else temperature,
    )


def get_rewrite_llm() -> ChatGoogleGenerativeAI:
    """Return the lightweight model used for contextual query rewriting."""
    settings = get_settings()
    # Deterministic output keeps rewritten queries stable for cache lookups.
    return _build_llm(settings.gemini_rewrite_model, 0.0)
