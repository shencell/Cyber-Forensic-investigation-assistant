"""Request pipeline orchestrator - the Hybrid Semantic Cache Middleware.

Implements the end-to-end flow mandated by the architecture spec for every
incoming query:

    1. Text normalisation        (static Indonesian slang/typo dictionary)
    2. Contextual query rewrite  (lightweight Gemini call + history)
    3. Supervisor routing        (route + is_cacheable decision)
    4. Conditional caching:
         - dynamic (SQL/analytics) -> bypass cache entirely
         - static  (legal RAG)     -> FAISS+SQLite cache:
               * HIT  -> return cached response (last_accessed refreshed)
               * MISS -> run agent, then store (with LRU eviction)

Exposed as an injectable singleton so FastAPI routes depend on it rather than
re-instantiating agents per request.
"""

from __future__ import annotations

import time

from fastapi.concurrency import run_in_threadpool

from app.agents.base import AgentResponse, AgentType
from app.agents.data_analytics_agent import DataAnalyticsAgent
from app.agents.forensic_sql_agent import ForensicSQLAgent
from app.agents.legal_rag_agent import LegalRAGAgent
from app.agents.supervisor import Supervisor
from app.core.logging import get_logger
from app.middleware.normalizer import normalize_text
from app.middleware.query_rewriter import rewrite_query
from app.middleware.semantic_cache import SemanticCache, get_semantic_cache

logger = get_logger(__name__)


class ForensicPipeline:
    """Composes the cache middleware with the multi-agent engine."""

    def __init__(self, cache: SemanticCache | None = None) -> None:
        self._cache = cache or get_semantic_cache()
        self._supervisor = Supervisor()
        self._legal_agent = LegalRAGAgent()
        self._sql_agent = ForensicSQLAgent()
        self._analytics_agent = DataAnalyticsAgent()

    async def process(
        self, message: str, history: list[dict[str, str]] | None = None
    ) -> dict:
        """Run the full pipeline for a single user message."""
        started = time.perf_counter()

        # --- Step 1: normalise -------------------------------------------------
        normalized = normalize_text(message)

        # --- Step 2: contextual rewrite ---------------------------------------
        rewritten = await rewrite_query(normalized, history)

        # --- Step 3: supervisor routing ---------------------------------------
        decision = await self._supervisor.route(rewritten)

        cached = False
        similarity: float | None = None

        # --- Step 4: conditional caching --------------------------------------
        if decision.is_cacheable:
            hit = await run_in_threadpool(self._cache.search, rewritten)
            if hit is not None:
                # Cache HIT - serve immediately.
                cached = True
                similarity = hit.similarity
                response = AgentResponse(
                    answer=hit.response,
                    agent=AgentType(hit.agent),
                    sources=hit.sources,
                    metadata={"cache_hit_count": hit.hit_count},
                )
            else:
                # Cache MISS - run the Legal RAG agent, then persist.
                response = await self._legal_agent.run(rewritten)
                await run_in_threadpool(
                    self._cache.add,
                    rewritten,            # prompt (post-rewrite)
                    rewritten,            # normalized prompt used as embedding key
                    response.answer,
                    response.agent.value,
                    response.sources,
                )
        else:
            # Dynamic query -> bypass cache entirely.
            response = await self._dispatch_dynamic(decision.route, rewritten)

        latency_ms = round((time.perf_counter() - started) * 1000, 2)

        result = response.to_dict()
        result.update(
            {
                "route": decision.route.value,
                "is_cacheable": decision.is_cacheable,
                "cached": cached,
                "similarity": similarity,
                "routing_reason": decision.reasoning,
                "original_query": message,
                "normalized_query": normalized,
                "rewritten_query": rewritten,
                "latency_ms": latency_ms,
            }
        )
        return result

    async def _dispatch_dynamic(self, route: AgentType, query: str) -> AgentResponse:
        if route == AgentType.DATA_ANALYTICS:
            return await self._analytics_agent.run(query)
        # Default dynamic route is the forensic SQL agent.
        return await self._sql_agent.run(query)


# Process-wide singleton.
_pipeline_singleton: ForensicPipeline | None = None


def get_pipeline() -> ForensicPipeline:
    """FastAPI dependency: return the shared pipeline instance."""
    global _pipeline_singleton
    if _pipeline_singleton is None:
        _pipeline_singleton = ForensicPipeline()
    return _pipeline_singleton
