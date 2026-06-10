"""Contextual query rewriting.

Step 2 of the cache middleware. Vague or follow-up questions ("kalau untuk yang
kedua bagaimana?", "dan dendanya?") are rewritten into standalone, self-contained
queries using a lightweight Gemini call grounded in recent conversation history.

A standalone query embeds and routes far more reliably, and it also makes the
semantic cache key stable across conversational phrasings.
"""

from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

from app.core.logging import get_logger
from app.llm.gemini import get_rewrite_llm, message_text

logger = get_logger(__name__)

# Only the last few turns are needed to resolve references.
_MAX_HISTORY_TURNS = 6

_REWRITE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Anda adalah komponen 'query rewriter' untuk asisten forensik & hukum siber. "
            "Tugas Anda: ubah pertanyaan pengguna terbaru menjadi pertanyaan MANDIRI "
            "(standalone) yang lengkap, dengan mengganti kata ganti/rujukan kontekstual "
            "berdasarkan riwayat percakapan.\n"
            "Aturan:\n"
            "1. Pertahankan bahasa asli pertanyaan (biasanya Bahasa Indonesia).\n"
            "2. Jika pertanyaan sudah mandiri, kembalikan apa adanya.\n"
            "3. JANGAN menjawab pertanyaan. Keluarkan HANYA teks pertanyaan yang sudah ditulis ulang.\n"
            "4. Jangan menambahkan penjelasan, tanda kutip, atau awalan apa pun.",
        ),
        (
            "human",
            "Riwayat percakapan:\n{history}\n\n"
            "Pertanyaan terbaru: {query}\n\n"
            "Pertanyaan mandiri:",
        ),
    ]
)


def _format_history(history: list[dict[str, str]]) -> str:
    recent = history[-_MAX_HISTORY_TURNS:]
    lines = []
    for turn in recent:
        role = turn.get("role", "user")
        speaker = "Pengguna" if role == "user" else "Asisten"
        content = (turn.get("content") or "").strip()
        if content:
            lines.append(f"{speaker}: {content}")
    return "\n".join(lines) if lines else "(tidak ada riwayat)"


async def rewrite_query(query: str, history: list[dict[str, str]] | None = None) -> str:
    """Rewrite ``query`` into a standalone question using ``history`` for context.

    Falls back to the original query if there is no history or the LLM call
    fails for any reason (rewriting is a best-effort enhancement, never a hard
    dependency).
    """
    if not history:
        return query

    try:
        chain = _REWRITE_PROMPT | get_rewrite_llm()
        result = await chain.ainvoke(
            {"history": _format_history(history), "query": query}
        )
        rewritten = message_text(result).strip()
        if not rewritten:
            return query
        if rewritten != query:
            logger.info("Rewrote query: %r -> %r", query, rewritten)
        return rewritten
    except Exception as exc:  # pragma: no cover - resilience path
        logger.warning("Query rewrite failed (%s); using original query.", exc)
        return query
