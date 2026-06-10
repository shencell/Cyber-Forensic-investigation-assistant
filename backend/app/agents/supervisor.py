"""Supervisor / Router.

Classifies an incoming (normalised + rewritten) query and decides:

* **route** - which specialised agent should handle it.
* **is_cacheable** - whether the answer may be served from / written to the
  semantic cache. Only the Legal RAG agent produces static, cacheable answers;
  the SQL and analytics agents read live data and must bypass the cache.

The classifier uses Gemini structured output, with a deterministic keyword
heuristic as a fallback so routing never hard-fails on an LLM/API error.
"""

from __future__ import annotations

import re

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from app.agents.base import AgentType
from app.core.logging import get_logger
from app.llm.gemini import get_llm

logger = get_logger(__name__)


class RouteDecision(BaseModel):
    """Structured routing decision produced by the supervisor LLM."""

    route: AgentType = Field(
        description=(
            "Agen tujuan: 'legal_rag' untuk pertanyaan teori/hukum (UU ITE, pasal, "
            "ancaman pidana); 'forensic_sql' untuk pertanyaan kuantitatif tentang "
            "log/data forensik (berapa, daftar, filter); 'data_analytics' untuk "
            "permintaan grafik/visualisasi/tren dari data."
        )
    )
    is_cacheable: bool = Field(
        description=(
            "True hanya jika jawabannya statis (legal_rag). False untuk pertanyaan "
            "yang membutuhkan data real-time (forensic_sql / data_analytics)."
        )
    )
    reasoning: str = Field(description="Alasan singkat pemilihan rute.")


_ROUTER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Anda adalah Supervisor untuk sistem multi-agen forensik & hukum siber. "
            "Klasifikasikan pertanyaan pengguna ke salah satu agen:\n\n"
            "1. legal_rag  -> pertanyaan teoretis/hukum: UU ITE, pasal, definisi, "
            "ancaman pidana, denda, hak/kewajiban hukum. (STATIS, cacheable)\n"
            "2. forensic_sql -> pertanyaan kuantitatif atas log forensik: jumlah, "
            "daftar, filter berdasarkan IP/user/waktu/severity. (DINAMIS)\n"
            "3. data_analytics -> permintaan grafik/visualisasi/tren/diagram dari "
            "data log forensik. (DINAMIS)\n\n"
            "Tetapkan is_cacheable=True HANYA untuk legal_rag.",
        ),
        ("human", "Pertanyaan: {query}"),
    ]
)

# --- Fallback heuristics -----------------------------------------------------
_ANALYTICS_KW = re.compile(
    r"\b(grafik|chart|visualisasi|diagram|plot|tren|trend|histogram|pie|bar|"
    r"gambarkan|tampilkan grafik|distribusi)\b",
    re.IGNORECASE,
)
_SQL_KW = re.compile(
    r"\b(berapa|jumlah|hitung|daftar|list|log|logs|ip|username|user|device|"
    r"severity|event|paling sering|terbanyak|kapan|tanggal|antara|filter|"
    r"count|top|case|kasus)\b",
    re.IGNORECASE,
)
_LEGAL_KW = re.compile(
    r"\b(uu|undang-undang|ite|pasal|hukum|pidana|denda|ancaman|sanksi|"
    r"pencemaran|defamasi|legal|peraturan|ayat)\b",
    re.IGNORECASE,
)


def _heuristic_route(query: str) -> RouteDecision:
    """Keyword-based fallback routing."""
    if _ANALYTICS_KW.search(query):
        route = AgentType.DATA_ANALYTICS
    elif _LEGAL_KW.search(query) and not _SQL_KW.search(query):
        route = AgentType.LEGAL_RAG
    elif _SQL_KW.search(query):
        route = AgentType.FORENSIC_SQL
    else:
        # Default to legal RAG for general/theoretical phrasing.
        route = AgentType.LEGAL_RAG
    return RouteDecision(
        route=route,
        is_cacheable=route == AgentType.LEGAL_RAG,
        reasoning="heuristic-fallback",
    )


class Supervisor:
    """Routes queries to the appropriate specialised agent."""

    async def route(self, query: str) -> RouteDecision:
        try:
            llm = get_llm(temperature=0.0).with_structured_output(RouteDecision)
            chain = _ROUTER_PROMPT | llm
            decision: RouteDecision = await chain.ainvoke({"query": query})
            # Enforce the cacheability invariant regardless of LLM output.
            decision.is_cacheable = decision.route == AgentType.LEGAL_RAG
            logger.info(
                "Supervisor routed to %s (cacheable=%s): %s",
                decision.route.value,
                decision.is_cacheable,
                decision.reasoning,
            )
            return decision
        except Exception as exc:  # pragma: no cover - resilience path
            logger.warning("LLM routing failed (%s); using heuristic fallback.", exc)
            return _heuristic_route(query)
