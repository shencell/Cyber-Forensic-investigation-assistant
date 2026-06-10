"""Chat endpoint - the single entrypoint into the multi-agent pipeline."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.schemas import ChatRequest, ChatResponse
from app.core.logging import get_logger
from app.services.pipeline import ForensicPipeline, get_pipeline
from app.services.session_store import SessionStore, get_session_store

logger = get_logger(__name__)

router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    pipeline: ForensicPipeline = Depends(get_pipeline),
    store: SessionStore = Depends(get_session_store),
) -> ChatResponse:
    """Process a user message end-to-end and return the assistant response.

    History resolution: client-supplied ``history`` wins; otherwise the
    server-side session history (keyed by ``session_id``) is used.
    """
    if request.history is not None:
        history = [m.model_dump() for m in request.history]
    else:
        history = store.get_history(request.session_id)

    result = await pipeline.process(request.message, history)

    # Persist the turn to the server-side session for future rewriting.
    store.append(request.session_id, "user", request.message)
    store.append(request.session_id, "assistant", result.get("answer", ""))

    return ChatResponse(**result)
