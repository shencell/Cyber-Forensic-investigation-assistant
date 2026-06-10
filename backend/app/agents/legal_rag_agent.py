"""Legal RAG agent.

Answers theoretical / legal questions (e.g. UU ITE) by retrieving the most
relevant chunks from the Chroma document store and grounding a Gemini answer in
them. Responses from this agent are *cacheable* (static knowledge).
"""

from __future__ import annotations

from fastapi.concurrency import run_in_threadpool
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from app.agents.base import AgentResponse, AgentType
from app.config import get_settings
from app.core.logging import get_logger
from app.llm.gemini import get_llm, message_text
from app.vectorstore.chroma_store import get_retriever

logger = get_logger(__name__)

_SYSTEM_PROMPT = (
    "Anda adalah Asisten Hukum Siber Indonesia yang ahli, khususnya mengenai "
    "Undang-Undang ITE dan hukum forensik digital. Jawab pertanyaan pengguna "
    "HANYA berdasarkan KONTEKS hukum yang diberikan di bawah ini.\n\n"
    "Aturan:\n"
    "1. Jawab dalam Bahasa Indonesia yang jelas dan profesional.\n"
    "2. Kutip nomor pasal/undang-undang yang relevan jika tersedia dalam konteks.\n"
    "3. Jika konteks tidak memuat jawabannya, katakan secara jujur bahwa "
    "informasi tersebut tidak ditemukan dalam dokumen, dan jangan mengarang.\n"
    "4. Berikan jawaban yang ringkas namun lengkap, lalu sebutkan dasar hukumnya."
)

_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", _SYSTEM_PROMPT),
        (
            "human",
            "KONTEKS HUKUM:\n{context}\n\n"
            "PERTANYAAN:\n{question}\n\n"
            "JAWABAN:",
        ),
    ]
)


def _format_context(docs: list[Document]) -> str:
    blocks = []
    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "dokumen")
        blocks.append(f"[Sumber {i} - {source}]\n{doc.page_content}")
    return "\n\n---\n\n".join(blocks) if blocks else "(tidak ada konteks)"


def _format_sources(docs: list[Document]) -> list[dict]:
    sources = []
    for doc in docs:
        snippet = doc.page_content.strip().replace("\n", " ")
        sources.append(
            {
                "source": doc.metadata.get("source", "dokumen"),
                "title": doc.metadata.get("title", ""),
                "snippet": (snippet[:300] + "...") if len(snippet) > 300 else snippet,
            }
        )
    return sources


class LegalRAGAgent:
    """Retrieval-augmented generation over the legal corpus."""

    def __init__(self) -> None:
        self._settings = get_settings()

    async def run(self, query: str) -> AgentResponse:
        retriever = get_retriever()
        # Retrieval triggers (CPU-bound) embedding + Chroma I/O -> threadpool.
        docs: list[Document] = await run_in_threadpool(retriever.invoke, query)

        if not docs:
            logger.info("Legal RAG: no documents retrieved for query.")
            return AgentResponse(
                answer=(
                    "Maaf, saya tidak menemukan dokumen hukum yang relevan untuk "
                    "menjawab pertanyaan ini. Pastikan korpus hukum telah di-ingest."
                ),
                agent=AgentType.LEGAL_RAG,
                metadata={"retrieved_chunks": 0},
            )

        chain = _PROMPT | get_llm()
        result = await chain.ainvoke(
            {"context": _format_context(docs), "question": query}
        )

        return AgentResponse(
            answer=message_text(result).strip(),
            agent=AgentType.LEGAL_RAG,
            sources=_format_sources(docs),
            metadata={"retrieved_chunks": len(docs)},
        )
